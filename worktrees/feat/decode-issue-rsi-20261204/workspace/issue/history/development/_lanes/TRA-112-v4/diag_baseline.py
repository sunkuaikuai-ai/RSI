#!/usr/bin/env python3
import os
import sys
import statistics
import torch

LANE = "/public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/decode-issue-rsi-20261204/workspace/issue/history/development/_lanes/TRA-112-v4"
sys.path.insert(0, f"{LANE}/py_overlay")
sys.path.insert(0, f"{LANE}/adapter-das")

import flash_mla
import flash_mla.cuda as fm
import lightop
import lightop.op as lo
from hcu_adapter.kernels.indexer_topk_lightop import select_topk

device = torch.device("cuda:0")


def bench_graph(fn, warmup=3, iters=100, repeats=5):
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
    alloc0 = torch.cuda.memory_allocated(device)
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
    alloc1 = torch.cuda.memory_allocated(device)
    assert alloc1 == alloc0, f"Graph replay allocated {alloc1 - alloc0} B!"
    return statistics.median(times)


def profile_ops(fn, label):
    # Warmup then profile 5 runs
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        for _ in range(5):
            fn()
        torch.cuda.synchronize()
    print(f"\n[Profile: {label}] (5 calls total)")
    for evt in prof.key_averages():
        if evt.device_time_total > 0:
            print(f"  {evt.key[:75]:75s} | calls={evt.count:3d} | avg={evt.device_time_total/evt.count:7.2f}us | tot={evt.device_time_total:8.2f}us")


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


def make_indices(bs, overlap_mode, total_slots, sq6_shape=True):
    M = bs * 6
    mi = torch.empty((bs, 6, 128), dtype=torch.int32, device=device)
    ei = torch.empty((bs, 6, 512), dtype=torch.int32, device=device)
    for r in range(bs):
        base_swa = (r * 256 + 128) % (total_slots - 256)
        if overlap_mode == "shared":
            m0 = torch.arange(base_swa, base_swa + 128, dtype=torch.int32, device=device)
            e0 = torch.randperm(total_slots, device=device, dtype=torch.int32)[:512]
            mi[r] = m0.unsqueeze(0).expand(6, 128)
            ei[r] = e0.unsqueeze(0).expand(6, 512)
        elif overlap_mode == "overlap90":
            # 90% overlap: ~565 unique extra tokens + SWA sliding by +1 (133 unique)
            pool = torch.randperm(total_slots, device=device, dtype=torch.int32)[:570]
            for t in range(6):
                mi[r, t] = torch.arange(base_swa + t, base_swa + t + 128, dtype=torch.int32, device=device)
                ei[r, t] = pool[torch.randperm(570, device=device)[:512]]
        elif overlap_mode == "overlap50":
            # ~50% overlap: ~1792 unique extra tokens
            common = torch.randperm(total_slots, device=device, dtype=torch.int32)[:256]
            uniq = torch.randperm(total_slots, device=device, dtype=torch.int32)[:6 * 256]
            for t in range(6):
                mi[r, t] = torch.arange(base_swa + t * 64, base_swa + t * 64 + 128, dtype=torch.int32, device=device)
                ei[r, t, :256] = common
                ei[r, t, 256:] = uniq[t * 256:(t + 1) * 256]
        else:  # disjoint
            perm = torch.randperm(total_slots, device=device, dtype=torch.int32)[:6 * 640]
            for t in range(6):
                mi[r, t] = perm[t * 640:t * 640 + 128]
                ei[r, t] = perm[t * 640 + 128:t * 640 + 640]
    if sq6_shape:
        ml = torch.full((bs,), 128, dtype=torch.int32, device=device)
        el = torch.full((bs,), 512, dtype=torch.int32, device=device)
        return mi, ml, ei, el
    else:
        return (
            mi.reshape(M, 1, 128).contiguous(),
            torch.full((M,), 128, dtype=torch.int32, device=device),
            ei.reshape(M, 1, 512).contiguous(),
            torch.full((M,), 512, dtype=torch.int32, device=device),
        )


def diag_flashmla():
    print("=== DIAG TRACK 1: FlashMLA (Cold-L2 8-slot x 5 = 40L vs Warm-L2) ===")
    torch.manual_seed(123)
    num_blocks, page_size = 1024, 64  # each kv_main+kv_extra = 2 * 1024 * 64 * 584 = 76.5 MB!
    N_SLOTS = 8  # 8 * 76.5 MB = 612 MB >> 8 MB L2!
    kv_mains = [make_fp8_kv(num_blocks, page_size) for _ in range(N_SLOTS)]
    kv_extras = [make_fp8_kv(num_blocks, page_size) for _ in range(N_SLOTS)]
    sink = torch.randn(64, dtype=torch.float32, device=device) * 0.5
    sm_scale = 512 ** -0.5

    for bs in (4, 5, 8):
        M = bs * 6
        q_sq6 = (torch.randn(bs, 6, 64, 512, device=device) * 0.3).to(torch.bfloat16)
        q_flat = q_sq6.reshape(M, 1, 64, 512).contiguous()
        mi, ml, ei, el = make_indices(bs, "overlap90", num_blocks * page_size, sq6_shape=False)
        mi6, ml6, ei6, el6 = make_indices(bs, "overlap90", num_blocks * page_size, sq6_shape=True)
        mi6_b = mi6[:, :1, :].expand(bs, 6, 128)
        ei6_b = ei6[:, :1, :].expand(bs, 6, 512)

        print(f"\n--- FlashMLA bs={bs} M={M} (90% overlap) ---")
        for label, opt_val, sp_val, is_sq6, is_bcast in [
            ("stock_flat(OPT=0)", "0", "", False, False),
            ("Hs8_s1_flat(OPT=1,s=1)", "1", "1", False, False),
            ("Hs8_s2_flat(OPT=1,s=2)", "1", "2", False, False),
            ("G1_s1_flat(OPT=2,s=1)", "2", "1", False, False),
            ("G1_s2_flat(OPT=2,s=2)", "2", "2", False, False),
            ("Sq3_s1_sq6_ov90(OPT=3,s=1)", "3", "1", True, False),
            ("Sq3_s2_sq6_ov90(OPT=3,s=2)", "3", "2", True, False),
            ("Sq3_s1_sq6_bcast(OPT=3,s=1)", "3", "1", True, True),
            ("Sq3_s2_sq6_bcast(OPT=3,s=2)", "3", "2", True, True),
            ("Sq2_s1_sq6_ov90(OPT=4,s=1)", "4", "1", True, False),
            ("Sq2_s2_sq6_ov90(OPT=4,s=2)", "4", "2", True, False),
        ]:
            os.environ["FLASH_MLA_MODEL1_OPT"] = opt_val
            if sp_val:
                os.environ["FLASH_MLA_MODEL1_SPLITS"] = sp_val
            else:
                os.environ.pop("FLASH_MLA_MODEL1_SPLITS", None)
            qq = q_sq6 if is_sq6 else q_flat
            mmi = (mi6_b if is_bcast else mi6) if is_sq6 else mi
            eei = (ei6_b if is_bcast else ei6) if is_sq6 else ei
            mml = ml6 if is_sq6 else ml
            eel = el6 if is_sq6 else el

            def run_40l():
                for L in range(40):
                    slot = L % N_SLOTS
                    fm.sparse_decode_fwd(
                        qq, kv_mains[slot], mmi, mml, sink, None, None,
                        kv_extras[slot], eei, eel, 512, sm_scale
                    )

            t_40l = bench_graph(run_40l, warmup=2, iters=20, repeats=3)
            print(f"  {label:30s}: 40L_cold={t_40l/1000.0:6.3f} ms ({t_40l/40.0:6.2f} us/L)", flush=True)

        if bs == 4:
            os.environ["FLASH_MLA_MODEL1_OPT"] = "3"
            os.environ["FLASH_MLA_MODEL1_SPLITS"] = "1"
            profile_ops(lambda: fm.sparse_decode_fwd(q_sq6, kv_mains[0], mi6, ml6, sink, None, None, kv_extras[0], ei6, el6, 512, sm_scale), "Sq3_s1_ov90 bs=4")
            os.environ["FLASH_MLA_MODEL1_SPLITS"] = "2"
            profile_ops(lambda: fm.sparse_decode_fwd(q_sq6, kv_mains[0], mi6, ml6, sink, None, None, kv_extras[0], ei6, el6, 512, sm_scale), "Sq3_s2_ov90 bs=4")
            os.environ["FLASH_MLA_MODEL1_OPT"] = "1"
            os.environ["FLASH_MLA_MODEL1_SPLITS"] = "1"
            profile_ops(lambda: fm.sparse_decode_fwd(q_flat, kv_mains[0], mi, ml, sink, None, None, kv_extras[0], ei, el, 512, sm_scale), "Hs8_s1_flat bs=4")

    del kv_mains, kv_extras
    torch.cuda.empty_cache()


def diag_fp4_and_topk():
    print("\n=== DIAG TRACK 2: FP4 Indexer + TopK-512 (Cold-L2 8-layer vs Warm-L2) ===")
    torch.manual_seed(42)
    ctx_len = 131072
    H = 32
    N_L = 8
    for bs in (4, 5):
        M = bs * 6
        pages_per_req = ctx_len // 64
        total_pages = bs * pages_per_req + 16
        qs, q_sfs, kvs, ws, cls, bts, outs = [], [], [], [], [], [], []
        for _ in range(N_L):
            q = torch.randint(0, 256, (M, 1, H, 64), dtype=torch.uint8, device=device)
            q_sf = torch.randint(124, 130, (M, 1, H, 4), dtype=torch.uint8, device=device).view(torch.int32).squeeze(-1).contiguous()
            kv = torch.empty((total_pages, 64 * 68), dtype=torch.uint8, device=device)
            kv[:, :64 * 64] = torch.randint(0, 256, (total_pages, 64 * 64), dtype=torch.uint8, device=device)
            kv[:, 64 * 64:] = torch.randint(124, 130, (total_pages, 256), dtype=torch.uint8, device=device)
            kv = kv.view(total_pages, 64, 1, 68)
            w = (torch.randn(M, H, dtype=torch.float32, device=device) * 0.25).contiguous()
            cl = torch.tensor([ctx_len - (5 - (i % 6)) for i in range(M)], dtype=torch.int32, device=device)
            bt = torch.empty((M, pages_per_req), dtype=torch.int32, device=device)
            for r in range(bs):
                p = torch.arange(r * pages_per_req, (r + 1) * pages_per_req, dtype=torch.int32, device=device)
                bt[r * 6:(r + 1) * 6] = p
            out = torch.empty((M, ctx_len), dtype=torch.float32, device=device)
            qs.append(q); q_sfs.append(q_sf); kvs.append(kv); ws.append(w)
            cls.append(cl); bts.append(bt); outs.append(out)

        print(f"\n--- FP4 Indexer bs={bs} M={M} (8 layers Cold-L2) ---")
        for label, mode in [("R6_REG(default)", "2"), ("R3_REG", "3"), ("stock(row_reuse)", "0")]:
            os.environ["LIGHTOP_FP4_REQ6"] = mode
            def run_fp4_8l():
                for L in range(N_L):
                    m = lo.get_paged_mqa_logits_fp4_metadata(cls[L], 64, 64, 6)
                    lo.paged_mqa_logits_fp4(qs[L], q_sfs[L], kvs[L], ws[L], cls[L], bts[L], m, ctx_len, 64, outs[L], 6)
            t_8l = bench_graph(run_fp4_8l, warmup=2, iters=30, repeats=3)
            print(f"  {label:20s}: 8L_cold={t_8l/1000.0:6.3f} ms ({t_8l/8.0:6.2f} us/L)", flush=True)

        if bs == 4:
            os.environ["LIGHTOP_FP4_REQ6"] = "2"
            m0 = lo.get_paged_mqa_logits_fp4_metadata(cls[0], 64, 64, 6)
            profile_ops(lambda: (lo.get_paged_mqa_logits_fp4_metadata(cls[0], 64, 64, 6), lo.paged_mqa_logits_fp4(qs[0], q_sfs[0], kvs[0], ws[0], cls[0], bts[0], m0, ctx_len, 64, outs[0], 6)), "FP4 R6_REG bs=4")
            os.environ["LIGHTOP_FP4_REQ6"] = "3"
            m1 = lo.get_paged_mqa_logits_fp4_metadata(cls[0], 64, 64, 6)
            profile_ops(lambda: (lo.get_paged_mqa_logits_fp4_metadata(cls[0], 64, 64, 6), lo.paged_mqa_logits_fp4(qs[0], q_sfs[0], kvs[0], ws[0], cls[0], bts[0], m1, ctx_len, 64, outs[0], 6)), "FP4 R3_REG bs=4")

        # TopK-512 on realistic FP4 ReLU logits (8 distinct layers)
        scores_l = []
        for _ in range(N_L):
            x = torch.relu(torch.randn((M, ctx_len), dtype=torch.float32, device=device) * 4.0 + 1.0)
            peaks = torch.randint(0, ctx_len, (M, 64), device=device)
            x.scatter_(1, peaks, torch.rand((M, 64), device=device) * 40.0 + 15.0)
            scores_l.append(x.contiguous())
        starts = torch.zeros(M, dtype=torch.int32, device=device)
        ends = cls[0]

        print(f"--- TopK-512 bs={bs} M={M} (8 layers Cold-L2) ---")
        for label, envv in [("fast_topk512", "1"), ("stock_topk", "0")]:
            os.environ["LIGHTOP_FAST_TOPK512"] = envv
            def run_tk_8l():
                for L in range(N_L):
                    select_topk(scores_l[L], starts, ends, 512, valid_lengths=ends)
            t_8l = bench_graph(run_tk_8l, warmup=2, iters=30, repeats=3)
            print(f"  {label:20s}: 8L_cold={t_8l/1000.0:6.3f} ms ({t_8l/8.0:6.2f} us/L)", flush=True)

        if bs == 4:
            os.environ["LIGHTOP_FAST_TOPK512"] = "1"
            profile_ops(lambda: select_topk(scores_l[0], starts, ends, 512, valid_lengths=ends), "TopK512 fast bs=4")

        del qs, q_sfs, kvs, ws, cls, bts, outs, scores_l
        torch.cuda.empty_cache()


if __name__ == "__main__":
    print("GPU:", torch.cuda.get_device_name(0))
    diag_flashmla()
    diag_fp4_and_topk()
