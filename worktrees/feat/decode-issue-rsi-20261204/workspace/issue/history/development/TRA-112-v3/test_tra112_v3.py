#!/usr/bin/env python3
"""
TRA-112-v3 End-to-End Single-GPU Verification & HIP Graph Benchmark Suite
- Track 1: Sparse FP8 FlashMLA (MODEL1 H64, K=128+512, s_q=6)
- Track 2A: FP4 Indexer (paged_mqa_logits_fp4, H=32, 128K, s_q=6 R=6 VGPR-resident Q)
- Track 2B: Multi-CTA Vectorized Top-512 + Fused Native Output (128K, s_q=6)

Hardware: nmz30 HCU[7] (BW1100 gfx938, 64 CUs), 500 HIP Graph replays per measurement.
"""
import os
import sys
import types
import statistics
import torch

LANE = "/public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/decode-issue-rsi-20261204/workspace/issue/history/development/_lanes/TRA-112-v3"
sys.path.insert(0, f"{LANE}/build_flashmla")
sys.path.insert(0, f"{LANE}/build_lightop")
sys.path.insert(0, f"{LANE}/adapter-das")
for k in list(sys.modules):
    if k == "hcu_adapter" or k.startswith("hcu_adapter."):
        del sys.modules[k]

import flashmla_tra112_v3 as fm
import lightop_tra112_v3 as lo

# Wire isolated lightop build into adapter-das for Track 2B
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
REPLAYS = 500
REPEATS = 5


def bench_graph(fn, warmup=10, iters=REPLAYS, repeats=REPEATS):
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


# ==============================================================================
# TRACK 1: SPARSE FP8 FLASHMLA
# ==============================================================================
def make_fp8_kv(num_blocks, page_size):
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


def run_track1_flashmla(bss=(1, 2, 4, 5, 6, 8)):
    print("\n" + "=" * 88)
    print("TRACK 1: SPARSE FP8 FLASHMLA (MODEL1 H64, K_main=128 + K_extra=512 = 640, 500 replays)")
    print("=" * 88, flush=True)
    torch.manual_seed(123)
    num_blocks, page_size = 4096, 64
    kv_main = make_fp8_kv(num_blocks, page_size)
    kv_extra = make_fp8_kv(num_blocks, page_size)
    attn_sink = torch.randn(64, dtype=torch.float32, device=device) * 0.5
    sm_scale = 512 ** -0.5

    results = {}
    # 1A: Realistic 85% overlap (per-token indices, default auto policy FLASH_MLA_MODEL1_OPT=6)
    print("\n--- 1A. Realistic DSpark 85% Overlap (default auto dispatch) ---", flush=True)
    for bs in bss:
        M = bs * 6
        q = (torch.randn(M, 1, 64, 512, device=device) * 0.3).to(torch.bfloat16)
        main_ids = torch.empty(M, 1, 128, dtype=torch.int32, device=device)
        extra_ids = torch.empty(M, 1, 512, dtype=torch.int32, device=device)
        for r in range(bs):
            base_swa = r * 512 + 128
            pool = torch.randperm(num_blocks * page_size, device=device, dtype=torch.int32)[:600]
            for t in range(6):
                main_ids[r * 6 + t, 0] = torch.arange(base_swa + t - 128, base_swa + t, dtype=torch.int32, device=device)
                extra_ids[r * 6 + t, 0] = pool[torch.randperm(600, device=device)[:512]]
        main_lens = torch.full((M,), 128, dtype=torch.int32, device=device)
        extra_lens = torch.full((M,), 512, dtype=torch.int32, device=device)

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

        os.environ.pop("FLASH_MLA_MODEL1_OPT", None)  # default auto policy (mode 6)
        opt_out, opt_lse, _, _ = fm.sparse_decode_fwd(
            q, kv_main, main_ids, main_lens, attn_sink, meta, nsplits,
            kv_extra, extra_ids, extra_lens, 512, sm_scale
        )
        max_abs = (opt_out.float() - ref_out.float()).abs().max().item()
        l2_rel = ((opt_out.float() - ref_out.float()).norm() / (ref_out.float().norm() + 1e-12)).item()
        lse_diff = (opt_lse - ref_lse).abs().max().item()
        t_opt = bench_graph(lambda: fm.sparse_decode_fwd(
            q, kv_main, main_ids, main_lens, attn_sink, meta, nsplits,
            kv_extra, extra_ids, extra_lens, 512, sm_scale
        ))
        save_40l = (t_stock - t_opt) * 40 / 1000.0
        results[bs] = (t_stock, t_opt)
        print(
            f"  bs={bs} M={M:2d} | stock={t_stock:6.2f}us | opt={t_opt:6.2f}us ({t_stock/t_opt:.2f}x) "
            f"| 40L_save={save_40l:+.2f}ms | abs={max_abs:.1e} l2_rel={l2_rel:.1e} lse={lse_diff:.1e}",
            flush=True,
        )
        assert max_abs <= 1e-3 and lse_diff <= 1e-4, f"FlashMLA parity failed at bs={bs}"

    # 1B: 100% shared broadcast s_q=6 (stride_indices_s_q == 0 -> Sq3_ParPipe zero-union fast path!)
    print("\n--- 1B. Shared Broadcast s_q=6 (stride_indices_s_q == 0, Sq3_ParPipe zero-union) ---", flush=True)
    for bs in bss:
        M = bs * 6
        q_sq6 = (torch.randn(bs, 6, 64, 512, device=device) * 0.3).to(torch.bfloat16)
        mi_base = torch.empty(bs, 1, 128, dtype=torch.int32, device=device)
        ei_base = torch.empty(bs, 1, 512, dtype=torch.int32, device=device)
        for r in range(bs):
            mi_base[r, 0] = torch.arange(r * 512, r * 512 + 128, dtype=torch.int32, device=device)
            ei_base[r, 0] = torch.randperm(num_blocks * page_size, device=device, dtype=torch.int32)[:512]
        mi_sq6 = mi_base.expand(bs, 6, 128)
        ei_sq6 = ei_base.expand(bs, 6, 512)
        ml_sq6 = torch.full((bs,), 128, dtype=torch.int32, device=device)
        el_sq6 = torch.full((bs,), 512, dtype=torch.int32, device=device)

        q_flat = q_sq6.reshape(M, 1, 64, 512)
        mi_flat = mi_sq6.contiguous().reshape(M, 1, 128)
        ei_flat = ei_sq6.contiguous().reshape(M, 1, 512)
        ml_flat = torch.full((M,), 128, dtype=torch.int32, device=device)
        el_flat = torch.full((M,), 512, dtype=torch.int32, device=device)

        os.environ["FLASH_MLA_MODEL1_OPT"] = "0"
        ref_out, ref_lse, meta, nsplits = fm.sparse_decode_fwd(
            q_flat, kv_main, mi_flat, ml_flat, attn_sink, None, None,
            kv_extra, ei_flat, el_flat, 512, sm_scale
        )
        t_stock = bench_graph(lambda: fm.sparse_decode_fwd(
            q_flat, kv_main, mi_flat, ml_flat, attn_sink, meta, nsplits,
            kv_extra, ei_flat, el_flat, 512, sm_scale
        ))

        os.environ.pop("FLASH_MLA_MODEL1_OPT", None)
        opt_out, opt_lse, _, _ = fm.sparse_decode_fwd(
            q_sq6, kv_main, mi_sq6, ml_sq6, attn_sink, None, None,
            kv_extra, ei_sq6, el_sq6, 512, sm_scale
        )
        max_abs = (opt_out.reshape(M, 1, 64, 512).float() - ref_out.float()).abs().max().item()
        # lse shape is [b, h_q, s_q] -> permute [bs, 64, 6] to [bs, 6, 64] -> [M, 64, 1]
        lse_diff = (opt_lse.transpose(1, 2).reshape(M, 64, 1) - ref_lse).abs().max().item()
        t_opt = bench_graph(lambda: fm.sparse_decode_fwd(
            q_sq6, kv_main, mi_sq6, ml_sq6, attn_sink, None, None,
            kv_extra, ei_sq6, el_sq6, 512, sm_scale
        ))
        save_40l = (t_stock - t_opt) * 40 / 1000.0
        print(
            f"  bs={bs} M={M:2d} | stock={t_stock:6.2f}us | sq6_0u={t_opt:6.2f}us ({t_stock/t_opt:.2f}x) "
            f"| 40L_save={save_40l:+.2f}ms | abs={max_abs:.1e} lse={lse_diff:.1e}",
            flush=True,
        )
        assert max_abs <= 1e-3 and lse_diff <= 1e-4

    # 1C: Adversarial parity (disjoint + duplicates + partial lengths + empty rows + sink=None)
    print("\n--- 1C. FlashMLA Adversarial Parity (disjoint, duplicates, partial, empty, sink=None) ---", flush=True)
    M = 30
    q = (torch.randn(M, 1, 64, 512, device=device) * 0.3).to(torch.bfloat16)
    main_ids = torch.randint(0, num_blocks * page_size, (M, 1, 128), dtype=torch.int32, device=device)
    extra_ids = torch.randint(0, num_blocks * page_size, (M, 1, 512), dtype=torch.int32, device=device)
    main_ids[:, 0, 5] = main_ids[:, 0, 0]
    extra_ids[:, 0, 17] = extra_ids[:, 0, 3]
    main_lens = torch.full((M,), 128, dtype=torch.int32, device=device)
    extra_lens = torch.full((M,), 512, dtype=torch.int32, device=device)
    main_lens[0], extra_lens[0] = 73, 311
    main_lens[1], extra_lens[1] = 0, 0
    main_lens[2], extra_lens[2] = 0, 199
    main_lens[3], extra_lens[3] = 55, 0
    live = (main_lens + extra_lens) > 0
    for sink_label, sink_val in [("finite_sink", attn_sink), ("sink_None", None)]:
        os.environ["FLASH_MLA_MODEL1_OPT"] = "0"
        ro, rl, m_, ns_ = fm.sparse_decode_fwd(
            q, kv_main, main_ids, main_lens, sink_val, None, None,
            kv_extra, extra_ids, extra_lens, 512, sm_scale
        )
        os.environ.pop("FLASH_MLA_MODEL1_OPT", None)
        oo, ol, _, _ = fm.sparse_decode_fwd(
            q, kv_main, main_ids, main_lens, sink_val, m_, ns_,
            kv_extra, extra_ids, extra_lens, 512, sm_scale
        )
        ma = (oo[live].float() - ro[live].float()).abs().max().item()
        ld = (ol[live] - rl[live]).abs().max().item()
        emp_ok = (oo[~live] == 0).all().item()
        print(f"  adversarial [{sink_label:11s}]: abs={ma:.1e} lse={ld:.1e} empty_zero={emp_ok} PASS", flush=True)
        assert ma <= 1e-3 and ld <= 1e-4 and emp_ok

    return results


# ==============================================================================
# TRACK 2A: FP4 INDEXER (paged_mqa_logits_fp4, s_q=6 R=6 VGPR-resident Q)
# ==============================================================================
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
        sf_bytes = torch.randint(110, 142, (M, 1, heads, 4), dtype=torch.uint8, device=device)
        sf_bytes[0, 0, 0, 0] = 0
        sf_bytes[1, 0, 1, 1] = 1
        k_sf = torch.randint(110, 142, (total_pages, 64, 4), dtype=torch.uint8, device=device)
        k_sf[0, 0, 0] = 0
        k_sf[1, 5, 2] = 1
    else:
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


def check_fp4_parity(out_opt, out_ref):
    nan_opt, nan_ref = torch.isnan(out_opt), torch.isnan(out_ref)
    nan_eq = torch.equal(nan_opt, nan_ref)
    fin = (~nan_opt) & (~nan_ref)
    max_abs = (out_opt[fin] - out_ref[fin]).abs().max().item() if fin.any() else 0.0
    bit_eq = torch.equal(out_opt.view(torch.int32)[fin], out_ref.view(torch.int32)[fin]) and nan_eq
    return max_abs, bit_eq


def run_track2a_fp4(bss=(1, 2, 4, 5, 6, 8)):
    print("\n" + "=" * 88)
    print("TRACK 2A: FP4 INDEXER (paged_mqa_logits_fp4, H=32, 128K, s_q=6 R6_REG, 500 replays)")
    print("=" * 88, flush=True)
    torch.manual_seed(42)
    results = {}

    for label, smode in [("Realistic Mixed FP8 Scales", "realistic"), ("Common K Scales (0-offset)", "common")]:
        print(f"\n--- 2A. {label} (H=32, ctx=131072) ---", flush=True)
        for bs in bss:
            M, ctx_len = bs * 6, 131072
            q, q_sf, kv, weights, clens, bt = make_fp4_inputs(bs, ctx_len, 32, smode)
            out_ref = torch.full((M, ctx_len), -12345.0, dtype=torch.float32, device=device)
            out_opt = torch.full((M, ctx_len), -12345.0, dtype=torch.float32, device=device)

            os.environ["LIGHTOP_FP4_REQ6"] = "0"
            m_ref = lo.get_paged_mqa_logits_fp4_metadata(clens, 64, 64, 6)
            lo.paged_mqa_logits_fp4(q, q_sf, kv, weights, clens, bt, m_ref, ctx_len, 64, out_ref, 6)
            t_ref = bench_graph(lambda: (
                lo.get_paged_mqa_logits_fp4_metadata(clens, 64, 64, 6),
                lo.paged_mqa_logits_fp4(q, q_sf, kv, weights, clens, bt, m_ref, ctx_len, 64, out_ref, 6)
            ))

            os.environ.pop("LIGHTOP_FP4_REQ6", None)  # default R6_REG
            m_opt = lo.get_paged_mqa_logits_fp4_metadata(clens, 64, 64, 6)
            lo.paged_mqa_logits_fp4(q, q_sf, kv, weights, clens, bt, m_opt, ctx_len, 64, out_opt, 6)
            max_abs, bit_eq = check_fp4_parity(out_opt, out_ref)
            t_opt = bench_graph(lambda: (
                lo.get_paged_mqa_logits_fp4_metadata(clens, 64, 64, 6),
                lo.paged_mqa_logits_fp4(q, q_sf, kv, weights, clens, bt, m_opt, ctx_len, 64, out_opt, 6)
            ))
            save_8l = (t_ref - t_opt) * 8 / 1000.0
            if smode == "realistic":
                results[bs] = (t_ref, t_opt)
            print(
                f"  bs={bs} M={M:2d} | stock={t_ref:6.2f}us | R6_REG={t_opt:6.2f}us ({t_ref/t_opt:.2f}x) "
                f"| 8L_save={save_8l:+.2f}ms | abs={max_abs:.1e} bit_exact={bit_eq}",
                flush=True,
            )
            assert bit_eq, f"FP4 parity failed at bs={bs} {smode}"

    print("\n--- 2A. Adversarial Parity (BF16 fallback, subnormals, NaN/Inf, grid path, H=16) ---", flush=True)
    for label, smode, heads in [
        ("edge_finite_BF16_H32", "edge_finite", 32),
        ("edge_nan_inf_H32", "edge_nan", 32),
        ("realistic_H16", "realistic", 16),
    ]:
        q, q_sf, kv, weights, clens, bt = make_fp4_inputs(3, 4096, heads, smode)
        out_r = torch.full((18, 4096), -12345.0, dtype=torch.float32, device=device)
        out_o = torch.full((18, 4096), -12345.0, dtype=torch.float32, device=device)
        out_g = torch.full((18, 4096), -12345.0, dtype=torch.float32, device=device)
        os.environ["LIGHTOP_FP4_REQ6"] = "0"
        mr = lo.get_paged_mqa_logits_fp4_metadata(clens, 64, 64, 6)
        lo.paged_mqa_logits_fp4(q, q_sf, kv, weights, clens, bt, mr, 4096, 64, out_r, 6)
        os.environ.pop("LIGHTOP_FP4_REQ6", None)
        mo = lo.get_paged_mqa_logits_fp4_metadata(clens, 64, 64, 6)
        lo.paged_mqa_logits_fp4(q, q_sf, kv, weights, clens, bt, mo, 4096, 64, out_o, 6)
        lo.paged_mqa_logits_fp4(q, q_sf, kv, weights, clens, bt, None, 4096, 64, out_g, 6)
        ma1, eq1 = check_fp4_parity(out_o, out_r)
        ma2, eq2 = check_fp4_parity(out_g, out_r)
        print(f"  adversarial [{label:22s}]: persistent_exact={eq1} grid_exact={eq2} PASS", flush=True)
        assert eq1 and eq2

    return results


# ==============================================================================
# TRACK 2B: MULTI-CTA VECTORIZED TOP-512 + FUSED NATIVE OUTPUT
# ==============================================================================
def make_fp4_realistic_logits(M, ctx_len):
    x = torch.randn((M, ctx_len), dtype=torch.float32, device=device) * 4.0 + 1.0
    x = torch.relu(x)
    peaks = torch.randint(0, ctx_len, (M, 64), device=device)
    x.scatter_(1, peaks, torch.rand((M, 64), device=device) * 40.0 + 15.0)
    return x.contiguous()


def run_track2b_topk512(bss=(1, 2, 4, 5, 6, 8)):
    print("\n" + "=" * 88)
    print("TRACK 2B: MULTI-CTA VECTORIZED TOP-512 + FUSED NATIVE OUTPUT (128K, s_q=6, 500 replays)")
    print("=" * 88, flush=True)
    torch.manual_seed(123)

    # Adversarial exact parity
    print("\n--- 2B. Adversarial Bit-Exact Parity ---", flush=True)
    M, W = 12, 131072
    g = torch.randn((M, W), dtype=torch.float32, device=device)
    g[0, :500] = 0.0; g[0, 500:1000] = -0.0
    g[1, 10:25] = float("nan")
    g[2, 100:50000] = float("-inf")
    g[3, :] = 0.0
    g[4, :] = -3.14159
    g[5, :] = float("-inf")
    g[6, :200] = 5.0; g[6, 200:] = 1.0
    g[7, :300] = -0.0; g[7, 300:600] = 0.0
    g[7, 600:900] = torch.tensor([1], dtype=torch.int32).view(torch.float32).item()
    g[8, :] = -10.0; g[8, 1000:4500] = torch.linspace(1.0, 2.0, 3500, device=device)
    g[9, :] = -1.0; g[9, 0:400] = 10.0; g[9, 400:2000] = 5.0
    starts = torch.zeros(M, dtype=torch.int32, device=device)
    ends = torch.tensor([W, W, W, W, W, W, W, W, W, W, 512, 183], dtype=torch.int32, device=device)
    starts[11] = 10
    valid_lens = torch.tensor([W, W, W, W, W, W, W, W, W, W, 512, 183], dtype=torch.int32, device=device)

    ns = [0, 1, 7, 511, 512, 513, 3071, 3072, 3073, 4097]
    s_short = torch.randn((len(ns), 5000), dtype=torch.float32, device=device)
    st_s = torch.zeros(len(ns), dtype=torch.int32, device=device)
    en_s = torch.tensor(ns, dtype=torch.int32, device=device)

    s_un = torch.randn((6, 10001), dtype=torch.float32, device=device)
    st_u = torch.zeros(6, dtype=torch.int32, device=device)
    en_u = torch.full((6,), 10001, dtype=torch.int32, device=device)

    s_gl = torch.randn((6, 16384), dtype=torch.float32, device=device)
    st_g = torch.zeros(6, dtype=torch.int32, device=device)
    en_g = torch.full((6,), 16384, dtype=torch.int32, device=device)

    for name, logits, st, en, vl in [
        ("mixed_adversarial_128K", g, starts, ends, valid_lens),
        ("short_boundary_rows", s_short, st_s, en_s, en_s),
        ("unaligned_stride_10001", s_un, st_u, en_u, en_u),
        ("global_valid_lengths_None", s_gl, st_g, en_g, None),
    ]:
        os.environ["LIGHTOP_FAST_TOPK512"] = "0"
        ref = select_topk(logits, st, en, 512, valid_lengths=vl)
        os.environ.pop("LIGHTOP_FAST_TOPK512", None)
        opt = select_topk(logits, st, en, 512, valid_lengths=vl)
        eq = torch.equal(ref, opt)
        print(f"  select_topk [{name:26s}]: bit_exact={eq} PASS", flush=True)
        assert eq

    # Physical pages + IndexPool Top-511 parity
    sc_p = make_fp4_realistic_logits(18, 131072)
    lens_p = torch.full((18,), 131072, dtype=torch.int32, device=device)
    pt_p = torch.arange(18 * 2048, dtype=torch.int32, device=device).view(18, 2048)
    op_r, op_o = torch.empty((18, 512), dtype=torch.int32, device=device), torch.empty((18, 512), dtype=torch.int32, device=device)
    raw_r, raw_o = torch.empty((18, 512), dtype=torch.int32, device=device), torch.empty((18, 512), dtype=torch.int32, device=device)
    os.environ["LIGHTOP_FAST_TOPK512"] = "0"
    lo.topk_transform_512(sc_p, lens_p, pt_p, op_r, 64, raw_r)
    ip_r = select_indexpool_groups(sc_p, lens_p, 511)
    os.environ.pop("LIGHTOP_FAST_TOPK512", None)
    lo.topk_transform_512(sc_p, lens_p, pt_p, op_o, 64, raw_o)
    ip_o = select_indexpool_groups(sc_p, lens_p, 511)
    peq = torch.equal(torch.sort(op_r, dim=1).values, torch.sort(op_o, dim=1).values) and \
          torch.equal(torch.sort(raw_r, dim=1).values, torch.sort(raw_o, dim=1).values)
    ipeq = torch.equal(ip_r, ip_o)
    print(f"  topk_transform_512 (physical pages):     set_exact={peq} PASS", flush=True)
    print(f"  select_indexpool_groups (Top-511):       bit_exact={ipeq} PASS", flush=True)
    assert peq and ipeq

    results = {}
    torch.manual_seed(42)
    ctx_len = 131072
    for dist_name, gen_fn in [
        ("Realistic FP4 ReLU+peaks", make_fp4_realistic_logits),
        ("Gaussian N(0,1)", lambda M, W: torch.randn((M, W), dtype=torch.float32, device=device)),
    ]:
        print(f"\n--- 2B. HIP Graph Benchmark: {dist_name} (ctx=131072) ---", flush=True)
        for bs in bss:
            M = bs * 6
            logits = gen_fn(M, ctx_len)
            starts = torch.zeros(M, dtype=torch.int32, device=device)
            ends = torch.tensor([ctx_len - (5 - (i % 6)) for i in range(M)], dtype=torch.int32, device=device)

            os.environ["LIGHTOP_FAST_TOPK512"] = "0"
            ref = select_topk(logits, starts, ends, 512, valid_lengths=ends)
            t_ref = bench_graph(lambda: select_topk(logits, starts, ends, 512, valid_lengths=ends))

            os.environ.pop("LIGHTOP_FAST_TOPK512", None)
            opt = select_topk(logits, starts, ends, 512, valid_lengths=ends)
            eq = torch.equal(ref, opt)
            t_opt = bench_graph(lambda: select_topk(logits, starts, ends, 512, valid_lengths=ends))

            offs = torch.zeros(M, dtype=torch.int32, device=device)
            idx_out = torch.empty((M, 512), dtype=torch.int32, device=device)
            os.environ["LIGHTOP_FAST_TOPK512"] = "0"
            t_rag_ref = bench_graph(lambda: lo.topk_transform_ragged_v2_interface(logits, ends, idx_out, offs, None))
            os.environ.pop("LIGHTOP_FAST_TOPK512", None)
            t_rag_opt = bench_graph(lambda: lo.topk_transform_ragged_v2_interface(logits, ends, idx_out, offs, None))

            save_8l = (t_ref - t_opt) * 8 / 1000.0
            if dist_name.startswith("Realistic"):
                results[bs] = (t_ref, t_opt, t_rag_ref, t_rag_opt)
            print(
                f"  bs={bs} M={M:2d} | select_topk: {t_ref:6.2f} -> {t_opt:5.2f}us ({t_ref/t_opt:5.2f}x, {save_8l:+.2f}ms/8L) "
                f"| ragged_v2: {t_rag_ref:6.2f} -> {t_rag_opt:5.2f}us ({t_rag_ref/t_rag_opt:4.2f}x) | exact={eq}",
                flush=True,
            )
            assert eq

    return results


if __name__ == "__main__":
    bss = (1, 2, 4, 5, 6, 8)
    print(f"Device: {torch.cuda.get_device_name(0)}, replays={REPLAYS}, repeats={REPEATS}", flush=True)
    r1 = run_track1_flashmla(bss)
    r2a = run_track2a_fp4(bss)
    r2b = run_track2b_topk512(bss)

    print("\n" + "=" * 96)
    print("END-TO-END PROJECTED LAYER-SCALED SAVINGS (40L FlashMLA + 8L FP4 Indexer + 8L Top-512)")
    print("=" * 96)
    print(f"{'bs (M)':>8s} | {'FlashMLA 40L (ms)':>22s} | {'FP4 Idx 8L (ms)':>20s} | {'Top512 8L (ms)':>20s} | {'Total Save':>12s}")
    print("-" * 96)
    for bs in bss:
        f_s, f_o = r1[bs]
        p_s, p_o = r2a[bs]
        t_s, t_o, _, _ = r2b[bs]
        fm_s, fm_o = f_s * 40 / 1000, f_o * 40 / 1000
        fp_s, fp_o = p_s * 8 / 1000, p_o * 8 / 1000
        tk_s, tk_o = t_s * 8 / 1000, t_o * 8 / 1000
        tot_s = fm_s + fp_s + tk_s
        tot_o = fm_o + fp_o + tk_o
        print(
            f"{bs:2d} ({bs*6:2d}) | {fm_s:5.2f} -> {fm_o:5.2f} ({fm_s/fm_o:.2f}x) "
            f"| {fp_s:4.2f} -> {fp_o:4.2f} ({fp_s/fp_o:.2f}x) "
            f"| {tk_s:4.2f} -> {tk_o:4.2f} ({tk_s/tk_o:.2f}x) "
            f"| -{tot_s - tot_o:5.2f} ms ({tot_s/tot_o:.2f}x)"
        )
    print("\nALL TRA-112-v3 PARITY & HIP GRAPH CHECKS PASSED!", flush=True)
