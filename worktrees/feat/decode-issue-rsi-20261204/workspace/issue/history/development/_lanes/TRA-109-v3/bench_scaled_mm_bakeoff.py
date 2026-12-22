#!/usr/bin/env python3
"""TRA-109-v3 HIP Graph Replay Bakeoff across all 9 INT8 scaled_mm shapes x 9 M buckets.

Modes:
  --mode lt_default : PR #303 int8_scaled_mm_cpp default heuristic (isolated HOME, tune=False)
  --mode lt_tuned   : PR #303 int8_scaled_mm_cpp offline tune=True (isolated HOME)
  --mode triton     : TRA-109-v2 Triton retile + Custom Split-K Triton INT8 (SPLIT_K=1,2,4,8)
  --mode summarize  : Combine JSONs and print full apples-to-apples tables + 40L Target & Draft sums
"""
import argparse
import ctypes
import json
import os
import sys
import time
from pathlib import Path

LANE = "/public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/decode-issue-rsi-20261204/workspace/issue/history/development/_lanes/TRA-109-v3"
SHAPES = [
    ("Q/KV-A",       1792,   5120),
    ("WQ-B",        32768,   1280),
    ("WO-B",         5120,   8192),
    ("SharedGateUp", 4608,   5120),
    ("SharedDown",   5120,   2304),
    ("IndexerWQB",   4096,   1280),
    ("EngramWKV",   25600,   6144),
    ("LMHead",     129280,   5120),
    ("MarkovHead", 129280,    256),
]
M_BUCKETS = (5, 6, 12, 18, 24, 30, 36, 42, 48)

# 40-layer Target weights (210 core calls + 1 LM Head = 211 calls)
TARGET_WEIGHTS_210 = {
    "Q/KV-A": 40,
    "WQ-B": 40,
    "WO-B": 40,
    "SharedGateUp": 40,
    "SharedDown": 40,
    "IndexerWQB": 8,
    "EngramWKV": 2,
}
TARGET_WEIGHTS_211 = {**TARGET_WEIGHTS_210, "LMHead": 1}

# Draft weights (3 layers + 3 context KV + 1 LM Head + 5 Markov Head = 24 calls)
# Note: in real Draft replay, backbone/context KV/LM Head run at M_draft (e.g. 5*num_reqs),
# while Markov Head runs 5 sequential steps at M = num_reqs (e.g. M=5 for 5 reqs / M_target=30).
DRAFT_WEIGHTS_SAME_M = {
    "Q/KV-A": 6,  # 3 context KV + 3 draft QKV-A
    "WQ-B": 3,
    "WO-B": 3,
    "SharedGateUp": 3,
    "SharedDown": 3,
    "LMHead": 1,
    "MarkovHead": 5,
}

L2_FLUSH_BYTES = 32 * 1024 * 1024  # 4x BW1100 8MB L2


def make_weight_ring(n, k, device="cuda"):
    """Create enough distinct weight buffers to span > 4x L2 (cold HBM every call)."""
    w_bytes = n * k
    if w_bytes >= 64 * 1024 * 1024:
        n_ring = 1
    else:
        n_ring = max(2, (L2_FLUSH_BYTES + w_bytes - 1) // w_bytes)
    weights = [torch.randint(-8, 9, (n, k), device=device, dtype=torch.int8) for _ in range(n_ring)]
    sws = [torch.rand((n, 1), device=device, dtype=torch.float32) * 0.02 + 0.001 for _ in range(n_ring)]
    return weights, sws


def bench_graph_replay(fn_step, n_calls, n_warmup=20, n_iters=500):
    """Capture fn_step (which invokes n_calls cold-L2 GEMMs) in a HIP Graph and time median of n_iters."""
    import numpy as np
    import torch

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        # Warmup eager (required for hipBLASLt handle/plan readiness + Triton JIT)
        out = fn_step()
    stream.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        out = fn_step()
    stream.synchronize()

    # Warmup replays
    with torch.cuda.stream(stream):
        for _ in range(n_warmup):
            graph.replay()
    stream.synchronize()

    starts = [torch.cuda.Event(enable_timing=True) for _ in range(n_iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(n_iters)]
    with torch.cuda.stream(stream):
        for i in range(n_iters):
            starts[i].record(stream)
            graph.replay()
            ends[i].record(stream)
    stream.synchronize()

    times_us = [s.elapsed_time(e) * 1000.0 / n_calls for s, e in zip(starts, ends)]
    del graph, starts, ends
    return float(np.median(times_us)), float(np.percentile(times_us, 10)), float(np.percentile(times_us, 90)), out


def check_exact_parity(out, a, w, sa, sw):
    """Verify exact L1 integer-dot -> fp32 scale -> bf16 parity on sampled rows/cols."""
    import torch
    # Check up to 8 rows and 64 cols (edges + strided interior) on GPU in fp64/int32
    m, k = a.shape
    n = w.shape[0]
    cols = torch.unique(torch.cat([
        torch.arange(0, min(16, n), device=a.device),
        torch.arange(max(0, n - 16), n, device=a.device),
        torch.linspace(0, n - 1, min(32, n), device=a.device).long(),
    ]))
    # Exact int32 matmul on subset of cols
    w_sub = w[cols]  # [C, K]
    acc = torch.matmul(a.to(torch.float32), w_sub.to(torch.float32).t())
    # Since |a|<=8, |w|<=8, |acc| <= 64*8192 = 524288 < 2^24, float32 matmul is exact integer!
    ref = (acc * sa.reshape(m, 1) * sw.reshape(n, 1)[cols].t()).to(torch.bfloat16)
    got = out[:, cols]
    diff = (got.float() - ref.float()).abs().max().item()
    exact = bool(torch.equal(got, ref))
    return exact, diff


# ---------------------------------------------------------------------------
# Custom Exact Split-K Triton INT8 GEMM (100% bitwise exact int32 reduction)
# ---------------------------------------------------------------------------
def build_triton_kernels():
    import triton
    import triton.language as tl

    @triton.jit
    def _int8_gemm_single_k(
        a_ptr, w_ptr, sa_ptr, sw_ptr, out_ptr,
        M, N, K,
        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_pid_n = tl.cdiv(N, BN)
        pid_m = pid // num_pid_n
        pid_n = pid % num_pid_n

        offs_m = pid_m * BM + tl.arange(0, BM)
        offs_n = pid_n * BN + tl.arange(0, BN)
        offs_k = tl.arange(0, BK)

        mask_m = offs_m < M
        mask_n = offs_n < N

        a_ptrs = a_ptr + offs_m[:, None].to(tl.int64) * K + offs_k[None, :].to(tl.int64)
        w_ptrs = w_ptr + offs_n[None, :].to(tl.int64) * K + offs_k[:, None].to(tl.int64)

        acc = tl.zeros((BM, BN), dtype=tl.int32)
        num_k = tl.cdiv(K, BK)
        for ki in range(0, num_k):
            if K % BK == 0:
                a = tl.load(a_ptrs, mask=mask_m[:, None], other=0)
                w = tl.load(w_ptrs, mask=mask_n[None, :], other=0)
            else:
                k_mask = (ki * BK + offs_k) < K
                a = tl.load(a_ptrs, mask=mask_m[:, None] & k_mask[None, :], other=0)
                w = tl.load(w_ptrs, mask=k_mask[:, None] & mask_n[None, :], other=0)
            acc = tl.dot(a, w, acc, out_dtype=tl.int32)
            a_ptrs += BK
            w_ptrs += BK

        sa = tl.load(sa_ptr + offs_m, mask=mask_m, other=0.0).to(tl.float32)
        sw = tl.load(sw_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        c = (acc.to(tl.float32) * sa[:, None] * sw[None, :]).to(tl.bfloat16)
        out_ptrs = out_ptr + offs_m[:, None].to(tl.int64) * N + offs_n[None, :].to(tl.int64)
        tl.store(out_ptrs, c, mask=mask_m[:, None] & mask_n[None, :])

    @triton.jit
    def _int8_gemm_splitk_stage1(
        a_ptr, w_ptr, partial_ptr,
        M, N, K,
        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, SPLIT_K: tl.constexpr,
    ):
        pid_mn = tl.program_id(0)
        pid_k = tl.program_id(1)
        num_pid_n = tl.cdiv(N, BN)
        pid_m = pid_mn // num_pid_n
        pid_n = pid_mn % num_pid_n

        k_tiles = tl.cdiv(K, BK)
        start_tile = (pid_k * k_tiles) // SPLIT_K
        end_tile = ((pid_k + 1) * k_tiles) // SPLIT_K

        offs_m = pid_m * BM + tl.arange(0, BM)
        offs_n = pid_n * BN + tl.arange(0, BN)
        offs_k = tl.arange(0, BK)

        mask_m = offs_m < M
        mask_n = offs_n < N

        base_k = start_tile * BK
        a_ptrs = a_ptr + offs_m[:, None].to(tl.int64) * K + (base_k + offs_k[None, :]).to(tl.int64)
        w_ptrs = w_ptr + offs_n[None, :].to(tl.int64) * K + (base_k + offs_k[:, None]).to(tl.int64)

        acc = tl.zeros((BM, BN), dtype=tl.int32)
        for ki in range(start_tile, end_tile):
            if K % BK == 0:
                a = tl.load(a_ptrs, mask=mask_m[:, None], other=0)
                w = tl.load(w_ptrs, mask=mask_n[None, :], other=0)
            else:
                k_mask = (ki * BK + offs_k) < K
                a = tl.load(a_ptrs, mask=mask_m[:, None] & k_mask[None, :], other=0)
                w = tl.load(w_ptrs, mask=k_mask[:, None] & mask_n[None, :], other=0)
            acc = tl.dot(a, w, acc, out_dtype=tl.int32)
            a_ptrs += BK
            w_ptrs += BK

        p_base = pid_k.to(tl.int64) * M * N
        p_ptrs = partial_ptr + p_base + offs_m[:, None].to(tl.int64) * N + offs_n[None, :].to(tl.int64)
        tl.store(p_ptrs, acc, mask=mask_m[:, None] & mask_n[None, :])

    @triton.jit
    def _int8_gemm_splitk_stage2(
        partial_ptr, sa_ptr, sw_ptr, out_ptr,
        M, N,
        SPLIT_K: tl.constexpr, BLOCK_N: tl.constexpr,
    ):
        row = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N

        stride_s = M.to(tl.int64) * N
        base = row.to(tl.int64) * N + offs_n.to(tl.int64)
        acc = tl.zeros((BLOCK_N,), dtype=tl.int32)
        for s in tl.static_range(SPLIT_K):
            acc += tl.load(partial_ptr + s * stride_s + base, mask=mask_n, other=0)
        sa = tl.load(sa_ptr + row).to(tl.float32)
        sw = tl.load(sw_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        c = (acc.to(tl.float32) * sa * sw).to(tl.bfloat16)
        tl.store(out_ptr + base, c, mask=mask_n)

    def run_custom_int8(a, w, sa, sw, *, bm, bn, bk, split_k, num_warps=4, num_stages=2, nonkdim=16):
        import torch
        m, k = a.shape
        n = w.shape[0]
        out = torch.empty((m, n), device=a.device, dtype=torch.bfloat16)
        if split_k == 1:
            grid = (triton.cdiv(m, bm) * triton.cdiv(n, bn),)
            _int8_gemm_single_k[grid](
                a, w, sa, sw, out, m, n, k,
                BM=bm, BN=bn, BK=bk,
                num_warps=num_warps, num_stages=num_stages,
                matrix_instr_nonkdim=nonkdim,
            )
            return out
        partial = torch.empty((split_k, m, n), device=a.device, dtype=torch.int32)
        grid1 = (triton.cdiv(m, bm) * triton.cdiv(n, bn), split_k)
        _int8_gemm_splitk_stage1[grid1](
            a, w, partial, m, n, k,
            BM=bm, BN=bn, BK=bk, SPLIT_K=split_k,
            num_warps=num_warps, num_stages=num_stages,
            matrix_instr_nonkdim=nonkdim,
        )
        block_red = 256 if n >= 256 else 128
        grid2 = (m, triton.cdiv(n, block_red))
        _int8_gemm_splitk_stage2[grid2](
            partial, sa, sw, out, m, n,
            SPLIT_K=split_k, BLOCK_N=block_red,
            num_warps=4, num_stages=1,
        )
        return out

    return run_custom_int8


def v2_tile(m, n, k):
    bm = 16 if m <= 16 else 32 if m <= 32 else 64
    if (n, k) in ((1792, 5120), (5120, 8192), (4608, 5120), (5120, 2304), (4096, 1280)):
        return bm, 32, 256
    elif (n, k) in ((32768, 1280), (25600, 6144)):
        return bm, 64, 256 if bm <= 32 else 128
    else:
        return bm, 128, 256


def run_lt(mode, out_path):
    iso_home = f"/tmp/tra109_v3_{mode}_home"
    os.makedirs(iso_home, exist_ok=True)
    os.environ["HOME"] = iso_home
    sys.path.insert(0, f"{LANE}/adapter-das")

    import torch
    from hcu_adapter.kernels import int8_scaled_mm_cpp as lt_mod

    lib = lt_mod._library()
    assert lib is not None
    name_fn = lib.hcu_int8_lt_name
    name_fn.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ctypes.c_size_t]
    name_fn.restype = ctypes.c_int

    def get_sol_name(m, n, k):
        buf = ctypes.create_string_buffer(512)
        rc = name_fn(0, m, n, k, buf, 512)
        return buf.value.decode() if rc == 1 else ""

    tune_flag = (mode == "lt_tuned")
    results = {}

    for label, n, k in SHAPES:
        weights, sws = make_weight_ring(n, k)
        n_ring = len(weights)
        results[label] = {}
        for m in M_BUCKETS:
            a = torch.randint(-8, 9, (m, k), device="cuda", dtype=torch.int8)
            sa = torch.rand((m, 1), device="cuda", dtype=torch.float32) * 0.02 + 0.001
            if tune_flag:
                t0 = time.perf_counter()
                out_t = lt_mod.try_scaled_mm(a, weights[0], sa, sws[0], tune=True)
                torch.cuda.synchronize()
                tune_s = time.perf_counter() - t0
                assert out_t is not None
            else:
                tune_s = 0.0

            def step():
                o = None
                for w, sw in zip(weights, sws):
                    o = lt_mod.try_scaled_mm(a, w, sa, sw, tune=False)
                    assert o is not None
                return o

            med, p10, p90, out = bench_graph_replay(step, n_ring, n_warmup=20, n_iters=500)
            exact, max_err = check_exact_parity(out, a, weights[-1], sa, sws[-1])
            sol = get_sol_name(m, n, k)
            results[label][str(m)] = {
                "median_us": round(med, 3),
                "p10_us": round(p10, 3),
                "p90_us": round(p90, 3),
                "n_ring": n_ring,
                "exact": exact,
                "max_err": max_err,
                "sol": sol,
                "tune_s": round(tune_s, 2),
            }
            print(f"[{mode}] {label:13s} M={m:2d} med={med:7.2f}us (p10={p10:6.2f}, p90={p90:6.2f}) ring={n_ring} exact={exact} err={max_err:.1e} sol={sol}", flush=True)
        del weights, sws
        torch.cuda.empty_cache()

    Path(out_path).write_text(json.dumps(results, indent=2))
    print(f"Saved {out_path}")


def run_triton(out_path):
    sys.path.insert(0, f"{LANE}/adapter-das")
    import torch
    from vllm.model_executor.layers.quantization.compressed_tensors.triton_scaled_mm import triton_scaled_mm

    run_custom_int8 = build_triton_kernels()
    results = {}

    for label, n, k in SHAPES:
        weights, sws = make_weight_ring(n, k)
        w_t_list = [w.t() for w in weights]
        n_ring = len(weights)
        results[label] = {}
        is_narrow = (n, k) in ((1792, 5120), (5120, 8192), (4608, 5120), (5120, 2304), (4096, 1280))
        is_markov = (n, k) == (129280, 256)

        for m in M_BUCKETS:
            a = torch.randint(-8, 9, (m, k), device="cuda", dtype=torch.int8)
            sa = torch.rand((m, 1), device="cuda", dtype=torch.float32) * 0.02 + 0.001
            entry = {}

            # 1. TRA-109-v2 Triton retile
            v2_bm, v2_bn, v2_bk = v2_tile(m, n, k)
            def step_v2():
                o = None
                for wt, sw in zip(w_t_list, sws):
                    o = triton_scaled_mm(
                        a, wt, sa, sw, torch.bfloat16, None,
                        block_size_m=v2_bm, block_size_n=v2_bn, block_size_k=v2_bk,
                        use_heuristic=False,
                    )
                return o

            med, p10, p90, out = bench_graph_replay(step_v2, n_ring, n_warmup=20, n_iters=500)
            exact, max_err = check_exact_parity(out, a, weights[-1], sa, sws[-1])
            entry["v2_retile"] = {
                "median_us": round(med, 3), "p10_us": round(p10, 3), "p90_us": round(p90, 3),
                "exact": exact, "max_err": max_err,
                "cfg": f"bm{v2_bm}_bn{v2_bn}_bk{v2_bk}",
            }

            # 2. Custom Triton Split-K / Tuned Single-K sweep
            bm = 16 if m <= 16 else 32 if m <= 32 else 64
            candidates = []
            if is_narrow:
                # Test SPLIT_K = 1, 2, 4, 8 across BN=32, 64 and BK=128, 256
                for sk in (1, 2, 4, 8):
                    for bn in (32, 64):
                        for bk in (256, 128):
                            if (k // bk) < sk:
                                continue
                            # Skip redundant slow combos
                            if sk == 1 and bk == 128:
                                continue
                            if sk == 8 and bn == 32 and n >= 4608 and bk == 256:
                                pass
                            candidates.append((bm, bn, bk, sk, 4, 2))
                # Also test num_warps=8 for BN=64
                if k >= 2304:
                    candidates.append((bm, 64, 256, 4, 8, 2))
                    candidates.append((bm, 64, 128, 4, 8, 2))
            elif is_markov:
                # K=256: single K-tile! Test BN=64, 128, 256 and warps=4, 8, stages=1, 2
                for bn in (64, 128, 256):
                    for nw in (4, 8):
                        for ns in (1, 2):
                            candidates.append((bm, bn, 256, 1, nw, ns))
                # Also SPLIT_K=2 with BK=128
                candidates.append((bm, 128, 128, 2, 4, 1))
            else:
                # Wide N: WQ-B (32768x1280), EngramWKV (25600x6144), LMHead (129280x5120)
                for bn in (64, 128):
                    for bk in (128, 256):
                        for nw in (4, 8):
                            candidates.append((bm, bn, bk, 1, nw, 2))
                if n <= 32768 and k >= 1280:
                    candidates.append((bm, 64, 128, 2, 4, 2))
                    candidates.append((bm, 128, 256, 2, 8, 2))

            best_cfg_name = None
            best_med = 1e18
            best_by_sk = {}

            for (cbm, cbn, cbk, csk, cnw, cns) in candidates:
                cname = f"sk{csk}_bm{cbm}_bn{cbn}_bk{cbk}_w{cnw}_s{cns}"
                def step_c(cbm=cbm, cbn=cbn, cbk=cbk, csk=csk, cnw=cnw, cns=cns):
                    o = None
                    for w, sw in zip(weights, sws):
                        o = run_custom_int8(
                            a, w, sa, sw,
                            bm=cbm, bn=cbn, bk=cbk, split_k=csk,
                            num_warps=cnw, num_stages=cns,
                        )
                    return o
                try:
                    cmed, cp10, cp90, cout = bench_graph_replay(step_c, n_ring, n_warmup=10, n_iters=200)
                    cexact, cerr = check_exact_parity(cout, a, weights[-1], sa, sws[-1])
                except Exception as exc:
                    print(f"  [skip {cname}] {exc}", flush=True)
                    continue
                if not cexact:
                    print(f"  [PARITY FAIL {cname}] max_err={cerr}", flush=True)
                    continue
                sk_key = f"sk{csk}"
                if sk_key not in best_by_sk or cmed < best_by_sk[sk_key]["median_us"]:
                    best_by_sk[sk_key] = {
                        "median_us": round(cmed, 3), "p10_us": round(cp10, 3), "p90_us": round(cp90, 3),
                        "exact": cexact, "max_err": cerr, "cfg": cname,
                        "params": [cbm, cbn, cbk, csk, cnw, cns],
                    }
                if cmed < best_med:
                    best_med = cmed
                    best_cfg_name = cname

            # Re-measure the overall best custom Triton config with full 500 replays
            if best_cfg_name is not None:
                best_rec = min(best_by_sk.values(), key=lambda x: x["median_us"])
                cbm, cbn, cbk, csk, cnw, cns = best_rec["params"]
                def step_best():
                    o = None
                    for w, sw in zip(weights, sws):
                        o = run_custom_int8(
                            a, w, sa, sw,
                            bm=cbm, bn=cbn, bk=cbk, split_k=csk,
                            num_warps=cnw, num_stages=cns,
                        )
                    return o
                fmed, fp10, fp90, fout = bench_graph_replay(step_best, n_ring, n_warmup=20, n_iters=500)
                fexact, ferr = check_exact_parity(fout, a, weights[-1], sa, sws[-1])
                entry["custom_best"] = {
                    "median_us": round(fmed, 3), "p10_us": round(fp10, 3), "p90_us": round(fp90, 3),
                    "exact": fexact, "max_err": ferr, "cfg": best_rec["cfg"],
                    "params": best_rec["params"],
                }
                entry["by_sk"] = best_by_sk

            results[label][str(m)] = entry
            v2u = entry["v2_retile"]["median_us"]
            bu = entry["custom_best"]["median_us"]
            bcfg = entry["custom_best"]["cfg"]
            sk_str = " ".join(f"{k}:{v['median_us']:.1f}" for k, v in sorted(best_by_sk.items()))
            print(f"[triton] {label:13s} M={m:2d} v2={v2u:7.2f}us  custom_best={bu:7.2f}us ({bcfg})  [{sk_str}]", flush=True)

        del weights, sws, w_t_list
        torch.cuda.empty_cache()

    Path(out_path).write_text(json.dumps(results, indent=2))
    print(f"Saved {out_path}")


def summarize(lt_def_path, lt_tun_path, trit_path, out_md):
    lt_def = json.loads(Path(lt_def_path).read_text())
    lt_tun = json.loads(Path(lt_tun_path).read_text())
    trit = json.loads(Path(trit_path).read_text())

    lines = []
    lines.append("# TRA-109-v3 HIP Graph Replay Bakeoff (nmz30 BW1100 GPU 6, median of 500 cold-L2 replays)\n")

    for m in M_BUCKETS:
        ms = str(m)
        lines.append(f"\n## M = {m}\n")
        lines.append("| Shape | (N, K) | SOL (us) | PR#303 Def (us) | PR#303 Tuned (us) | v2 Triton (us) | Custom Best (us) | Winner | Custom Config |")
        lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |")
        tot_210 = {k: 0.0 for k in ("sol", "lt_def", "lt_tun", "v2", "custom", "hybrid")}
        tot_211 = {k: 0.0 for k in ("sol", "lt_def", "lt_tun", "v2", "custom", "hybrid")}
        tot_draft = {k: 0.0 for k in ("sol", "lt_def", "lt_tun", "v2", "custom", "hybrid")}
        for label, n, k in SHAPES:
            sol = (n * k) / (1761.0 * 1e3)  # us at 1761 GB/s
            d = lt_def[label][ms]["median_us"]
            t = lt_tun[label][ms]["median_us"]
            v = trit[label][ms]["v2_retile"]["median_us"]
            c = trit[label][ms]["custom_best"]["median_us"]
            ccfg = trit[label][ms]["custom_best"]["cfg"]
            cands = {"lt_def": d, "lt_tun": t, "v2": v, "custom": c}
            wname = min(cands, key=cands.get)
            wval = cands[wname]
            lines.append(f"| {label} | ({n}, {k}) | {sol:.1f} | {d:.2f} | {t:.2f} | {v:.2f} | {c:.2f} | **{wname}** ({wval:.2f}) | `{ccfg}` |")
            if label in TARGET_WEIGHTS_210:
                cnt = TARGET_WEIGHTS_210[label]
                for key, val in (("sol", sol), ("lt_def", d), ("lt_tun", t), ("v2", v), ("custom", c), ("hybrid", wval)):
                    tot_210[key] += cnt * val / 1000.0
            if label in TARGET_WEIGHTS_211:
                cnt = TARGET_WEIGHTS_211[label]
                for key, val in (("sol", sol), ("lt_def", d), ("lt_tun", t), ("v2", v), ("custom", c), ("hybrid", wval)):
                    tot_211[key] += cnt * val / 1000.0
            if label in DRAFT_WEIGHTS_SAME_M:
                cnt = DRAFT_WEIGHTS_SAME_M[label]
                for key, val in (("sol", sol), ("lt_def", d), ("lt_tun", t), ("v2", v), ("custom", c), ("hybrid", wval)):
                    tot_draft[key] += cnt * val / 1000.0

        lines.append(f"| **Target 210 calls (ms)** | 40L excl LM | **{tot_210['sol']:.3f}** | **{tot_210['lt_def']:.3f}** | **{tot_210['lt_tun']:.3f}** | **{tot_210['v2']:.3f}** | **{tot_210['custom']:.3f}** | **hybrid: {tot_210['hybrid']:.3f} ms** | save vs v2: {tot_210['v2']-tot_210['hybrid']:+.3f} ms |")
        lines.append(f"| **Target 211 calls (ms)** | 40L + 1 LM | **{tot_211['sol']:.3f}** | **{tot_211['lt_def']:.3f}** | **{tot_211['lt_tun']:.3f}** | **{tot_211['v2']:.3f}** | **{tot_211['custom']:.3f}** | **hybrid: {tot_211['hybrid']:.3f} ms** | save vs v2: {tot_211['v2']-tot_211['hybrid']:+.3f} ms |")
        lines.append(f"| **Draft 24 calls (ms)** | 3L+ctx+LM+5Mk | **{tot_draft['sol']:.3f}** | **{tot_draft['lt_def']:.3f}** | **{tot_draft['lt_tun']:.3f}** | **{tot_draft['v2']:.3f}** | **{tot_draft['custom']:.3f}** | **hybrid: {tot_draft['hybrid']:.3f} ms** | save vs v2: {tot_draft['v2']-tot_draft['hybrid']:+.3f} ms |")

    text = "\n".join(lines) + "\n"
    Path(out_md).write_text(text)
    print(text)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["lt_default", "lt_tuned", "triton", "summarize"], required=True)
    p.add_argument("--out", default=f"{LANE}/bakeoff_out.json")
    args = p.parse_args()
    if args.mode in ("lt_default", "lt_tuned"):
        import torch
        run_lt(args.mode, args.out)
    elif args.mode == "triton":
        import torch
        run_triton(args.out)
    elif args.mode == "summarize":
        summarize(
            f"{LANE}/bakeoff_lt_default.json",
            f"{LANE}/bakeoff_lt_tuned.json",
            f"{LANE}/bakeoff_triton.json",
            args.out,
        )
