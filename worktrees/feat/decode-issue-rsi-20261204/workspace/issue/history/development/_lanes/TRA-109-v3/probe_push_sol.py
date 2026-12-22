#!/usr/bin/env python3
"""Deep SOL probe on nmz30 BW1100 GPU 6:
1. Check if hipBLASLt has faster GSU>1 solutions when workspace > 0 (32MB).
2. Break down Triton Split-K Stage 1 vs Stage 2 latency.
3. Sweep Triton compiler knobs (waves_per_eu, kpack, num_stages, num_warps, BN, BK, SPLIT_K)
   on Q/KV-A, WO-B, SharedGateUp, SharedDown, WQ-B, LMHead (M=24, M=36), MarkovHead (M=5).
4. Test single-kernel atomic-counter Split-K Triton vs 2-stage Split-K Triton.
"""
import ctypes
import os
import subprocess
import sys
import tempfile
from pathlib import Path

LANE = "/public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/decode-issue-rsi-20261204/workspace/issue/history/development/_lanes/TRA-109-v3"
sys.path.insert(0, f"{LANE}/adapter-das")

import numpy as np
import torch
import triton
import triton.language as tl

# ---------------------------------------------------------------------------
# 1. Probe hipBLASLt with 32MB workspace (GSU > 1 enabled!)
# ---------------------------------------------------------------------------
CPP_PROBE = r'''
#include <hipblaslt/hipblaslt-ext.hpp>
#include <hip/hip_runtime.h>
#include <algorithm>
#include <array>
#include <cstdio>
#include <string>
#include <vector>

extern "C" void probe_lt_ws(int m, int n, int k, const void* a, const void* w,
                            const void* sa, const void* sw, void* out,
                            void* ws, size_t ws_bytes, void* raw_stream) {
    hipblasLtHandle_t handle;
    hipblasLtCreate(&handle);
    hipblasLtMatmulDesc_t desc;
    hipblasLtMatmulDescCreate(&desc, HIPBLAS_COMPUTE_32I, HIP_R_32F);
    hipblasOperation_t ta = HIPBLAS_OP_T, tb = HIPBLAS_OP_N;
    hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta));
    hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb));
    auto mode = HIPBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F;
    hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_A_SCALE_MODE, &mode, sizeof(mode));
    hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_B_SCALE_MODE, &mode, sizeof(mode));
    auto epilogue = HIPBLASLT_EPILOGUE_DEFAULT;
    hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue));
    hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sw, sizeof(sw));
    hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sa, sizeof(sa));

    hipblasLtMatrixLayout_t la, lb, lc, ld;
    hipblasLtMatrixLayoutCreate(&la, HIP_R_8I, k, n, k);
    hipblasLtMatrixLayoutCreate(&lb, HIP_R_8I, k, m, k);
    hipblasLtMatrixLayoutCreate(&lc, HIP_R_32I, n, m, n);
    hipblasLtMatrixLayoutCreate(&ld, HIP_R_16BF, n, m, n);

    hipblasLtMatmulPreference_t pref;
    hipblasLtMatmulPreferenceCreate(&pref);
    hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes));

    std::vector<hipblasLtMatmulHeuristicResult_t> choices(256);
    int count = 0;
    hipblasLtMatmulAlgoGetHeuristic(handle, desc, la, lb, lc, ld, pref, 256, choices.data(), &count);

    auto stream = static_cast<hipStream_t>(raw_stream);
    hipEvent_t s, e;
    hipEventCreate(&s); hipEventCreate(&e);
    const int32_t alpha = 1, beta = 0;

    int gsu_cnt = 0;
    float best_ws0 = 1e9f, best_all = 1e9f;
    std::string best_ws0_name, best_all_name;
    size_t best_all_ws = 0;

    for (int i = 0; i < count; ++i) {
        if (choices[i].state != HIPBLAS_STATUS_SUCCESS) continue;
        std::string name = hipblaslt_ext::getSolutionNameFromAlgo(handle, choices[i].algo);
        if (name.find("GSU") != std::string::npos && name.find("GSU1_SU0") == std::string::npos) {
            gsu_cnt++;
        }
        // Quick graph time (16 calls)
        hipGraph_t g = nullptr; hipGraphExec_t ge = nullptr;
        hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal);
        for (int r = 0; r < 16; ++r) {
            hipblasLtMatmul(handle, desc, &alpha, w, la, a, lb, &beta, out, lc, out, ld,
                            &choices[i].algo, ws, choices[i].workspaceSize, stream);
        }
        if (hipStreamEndCapture(stream, &g) != hipSuccess) continue;
        hipGraphInstantiate(&ge, g, nullptr, nullptr, 0);
        for (int r = 0; r < 3; ++r) hipGraphLaunch(ge, stream);
        hipStreamSynchronize(stream);
        std::array<float, 5> ts{};
        for (float& t : ts) {
            hipEventRecord(s, stream);
            hipGraphLaunch(ge, stream);
            hipEventRecord(e, stream);
            hipEventSynchronize(e);
            hipEventElapsedTime(&t, s, e);
        }
        std::sort(ts.begin(), ts.end());
        float us = ts[2] * 1000.0f / 16.0f;
        hipGraphExecDestroy(ge); hipGraphDestroy(g);

        if (choices[i].workspaceSize == 0 && us < best_ws0) {
            best_ws0 = us; best_ws0_name = name;
        }
        if (us < best_all) {
            best_all = us; best_all_name = name; best_all_ws = choices[i].workspaceSize;
        }
    }
    std::printf("M=%2d N=%6d K=%4d count=%3d gsu_choices=%2d | best_ws0=%6.2fus (%s) | best_any=%6.2fus ws=%zu (%s)\n",
                m, n, k, count, gsu_cnt, best_ws0, best_ws0_name.c_str(), best_all, best_all_ws, best_all_name.c_str());
    std::fflush(stdout);
    hipEventDestroy(s); hipEventDestroy(e);
    hipblasLtMatmulPreferenceDestroy(pref);
    hipblasLtMatrixLayoutDestroy(la); hipblasLtMatrixLayoutDestroy(lb);
    hipblasLtMatrixLayoutDestroy(lc); hipblasLtMatrixLayoutDestroy(ld);
    hipblasLtMatmulDescDestroy(desc);
    hipblasLtDestroy(handle);
}
'''

print("=== 1. Probing hipBLASLt with 32MB workspace (GSU > 1) ===")
tmpd = tempfile.mkdtemp(prefix="lt_ws_probe_")
src_p = Path(tmpd) / "probe.cpp"
so_p = Path(tmpd) / "probe.so"
src_p.write_text(CPP_PROBE)
subprocess.run([
    "g++", "-std=c++17", "-D__HIP_PLATFORM_AMD__", "-O2", "-shared", "-fPIC",
    "-I/opt/dtk/include", "-L/opt/dtk/lib", "-Wl,-rpath,/opt/dtk/lib",
    str(src_p), "-lhipblaslt", "-lamdhip64", "-o", str(so_p),
], check=True)
lib = ctypes.CDLL(str(so_p))
lib.probe_lt_ws.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p,
]

ws = torch.empty(32 * 1024 * 1024, dtype=torch.uint8, device="cuda")
st = torch.cuda.Stream()
for (m, n, k) in [
    (24, 1792, 5120), (36, 1792, 5120),
    (24, 5120, 8192), (36, 5120, 8192),
    (24, 4608, 5120), (36, 4608, 5120),
    (24, 5120, 2304), (36, 5120, 2304),
    (24, 4096, 1280),
    (24, 32768, 1280), (36, 32768, 1280),
    (5, 129280, 256),
]:
    a = torch.randint(-8, 9, (m, k), device="cuda", dtype=torch.int8)
    w = torch.randint(-8, 9, (n, k), device="cuda", dtype=torch.int8)
    sa = torch.ones((m, 1), device="cuda", dtype=torch.float32) * 0.01
    sw = torch.ones((n, 1), device="cuda", dtype=torch.float32) * 0.01
    out = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
    torch.cuda.synchronize()
    lib.probe_lt_ws(m, n, k, a.data_ptr(), w.data_ptr(), sa.data_ptr(), sw.data_ptr(),
                    out.data_ptr(), ws.data_ptr(), ws.numel(), st.cuda_stream)
del ws
torch.cuda.empty_cache()

# ---------------------------------------------------------------------------
# 2. Triton deep tuning: Stage 1 vs Stage 2 breakdown + compiler knobs + single-kernel atomic
# ---------------------------------------------------------------------------
@triton.jit
def _sk1_kernel(
    a_ptr, w_ptr, sa_ptr, sw_ptr, out_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    USE_CACHE_CG: tl.constexpr = False,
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
    for ki in range(0, tl.cdiv(K, BK)):
        a = tl.load(a_ptrs, mask=mask_m[:, None], other=0)
        if USE_CACHE_CG:
            w = tl.load(w_ptrs, mask=mask_n[None, :], other=0, cache_modifier=".cg")
        else:
            w = tl.load(w_ptrs, mask=mask_n[None, :], other=0)
        acc = tl.dot(a, w, acc, out_dtype=tl.int32)
        a_ptrs += BK
        w_ptrs += BK

    sa = tl.load(sa_ptr + offs_m, mask=mask_m, other=0.0).to(tl.float32)
    sw = tl.load(sw_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    c = (acc.to(tl.float32) * sa[:, None] * sw[None, :]).to(tl.bfloat16)
    tl.store(out_ptr + offs_m[:, None].to(tl.int64) * N + offs_n[None, :].to(tl.int64),
             c, mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _sk_stage1(
    a_ptr, w_ptr, partial_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, SPLIT_K: tl.constexpr,
    USE_CACHE_CG: tl.constexpr = False,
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
        a = tl.load(a_ptrs, mask=mask_m[:, None], other=0)
        if USE_CACHE_CG:
            w = tl.load(w_ptrs, mask=mask_n[None, :], other=0, cache_modifier=".cg")
        else:
            w = tl.load(w_ptrs, mask=mask_n[None, :], other=0)
        acc = tl.dot(a, w, acc, out_dtype=tl.int32)
        a_ptrs += BK
        w_ptrs += BK

    p_base = pid_k.to(tl.int64) * M * N
    tl.store(partial_ptr + p_base + offs_m[:, None].to(tl.int64) * N + offs_n[None, :].to(tl.int64),
             acc, mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _sk_stage2(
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


# Single-kernel Split-K using atomic_add on int32 counter + persistent self-reset!
# Notice: counter starts at 0. Each split CTA writes its partial[pid_k, m, n],
# then fence + atomic_add(counter[tile], 1). The LAST CTA (old == SPLIT_K - 1)
# resets counter[tile] = 0, reads all SPLIT_K partials, scales, and stores out!
# ZERO memset, ZERO Stage 2 launch, 100% bitwise exact int32 sum!
@triton.jit
def _sk_single_kernel(
    a_ptr, w_ptr, sa_ptr, sw_ptr, partial_ptr, counter_ptr, out_ptr,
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
        a = tl.load(a_ptrs, mask=mask_m[:, None], other=0)
        w = tl.load(w_ptrs, mask=mask_n[None, :], other=0)
        acc = tl.dot(a, w, acc, out_dtype=tl.int32)
        a_ptrs += BK
        w_ptrs += BK

    # Store partial sum in tile-packed layout [num_tiles, SPLIT_K, BM, BN]
    tile_base = (pid_mn.to(tl.int64) * SPLIT_K + pid_k) * (BM * BN)
    elem_off = tl.arange(0, BM)[:, None] * BN + tl.arange(0, BN)[None, :]
    tl.store(partial_ptr + tile_base + elem_off, acc)
    tl.debug_barrier()
    # Signal completion with release semantics
    done = tl.atomic_add(counter_ptr + pid_mn, 1, sem="acq_rel")
    if done == SPLIT_K - 1:
        tl.store(counter_ptr + pid_mn, 0)
        total = tl.zeros((BM, BN), dtype=tl.int32)
        base_tile = pid_mn.to(tl.int64) * SPLIT_K * (BM * BN)
        for s in tl.static_range(SPLIT_K):
            total += tl.load(partial_ptr + base_tile + s * (BM * BN) + elem_off)
        sa = tl.load(sa_ptr + offs_m, mask=mask_m, other=0.0).to(tl.float32)
        sw = tl.load(sw_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        c = (total.to(tl.float32) * sa[:, None] * sw[None, :]).to(tl.bfloat16)
        tl.store(out_ptr + offs_m[:, None].to(tl.int64) * N + offs_n[None, :].to(tl.int64),
                 c, mask=mask_m[:, None] & mask_n[None, :])


# Two-M-half single-pass kernel for M=33..48:
# Instead of BM=64 (32KB VGPRs!), keep BM=32? Or load W[BN, BK] ONCE and multiply by A_lo[32, BK] and A_hi[16, BK]!
@triton.jit
def _sk1_48_kernel(
    a_ptr, w_ptr, sa_ptr, sw_ptr, out_ptr,
    M, N, K,
    BN: tl.constexpr, BK: tl.constexpr,
):
    pid_n = tl.program_id(0)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    mask_n = offs_n < N

    offs_m0 = tl.arange(0, 32)
    offs_m1 = 32 + tl.arange(0, 16)
    mask_m0 = offs_m0 < M
    mask_m1 = offs_m1 < M

    a0_ptrs = a_ptr + offs_m0[:, None].to(tl.int64) * K + offs_k[None, :].to(tl.int64)
    a1_ptrs = a_ptr + offs_m1[:, None].to(tl.int64) * K + offs_k[None, :].to(tl.int64)
    w_ptrs = w_ptr + offs_n[None, :].to(tl.int64) * K + offs_k[:, None].to(tl.int64)

    acc0 = tl.zeros((32, BN), dtype=tl.int32)
    acc1 = tl.zeros((16, BN), dtype=tl.int32)
    for ki in range(0, tl.cdiv(K, BK)):
        w = tl.load(w_ptrs, mask=mask_n[None, :], other=0)
        a0 = tl.load(a0_ptrs, mask=mask_m0[:, None], other=0)
        acc0 = tl.dot(a0, w, acc0, out_dtype=tl.int32)
        a1 = tl.load(a1_ptrs, mask=mask_m1[:, None], other=0)
        acc1 = tl.dot(a1, w, acc1, out_dtype=tl.int32)
        a0_ptrs += BK
        a1_ptrs += BK
        w_ptrs += BK

    sw = tl.load(sw_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    sa0 = tl.load(sa_ptr + offs_m0, mask=mask_m0, other=0.0).to(tl.float32)
    c0 = (acc0.to(tl.float32) * sa0[:, None] * sw[None, :]).to(tl.bfloat16)
    tl.store(out_ptr + offs_m0[:, None].to(tl.int64) * N + offs_n[None, :].to(tl.int64),
             c0, mask=mask_m0[:, None] & mask_n[None, :])
    sa1 = tl.load(sa_ptr + offs_m1, mask=mask_m1, other=0.0).to(tl.float32)
    c1 = (acc1.to(tl.float32) * sa1[:, None] * sw[None, :]).to(tl.bfloat16)
    tl.store(out_ptr + offs_m1[:, None].to(tl.int64) * N + offs_n[None, :].to(tl.int64),
             c1, mask=mask_m1[:, None] & mask_n[None, :])


def bench(fn, n_calls, n_iters=200):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        out = fn()
    stream.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=stream):
        out = fn()
    stream.synchronize()
    with torch.cuda.stream(stream):
        for _ in range(15):
            g.replay()
    stream.synchronize()
    ss = [torch.cuda.Event(enable_timing=True) for _ in range(n_iters)]
    ee = [torch.cuda.Event(enable_timing=True) for _ in range(n_iters)]
    with torch.cuda.stream(stream):
        for i in range(n_iters):
            ss[i].record(stream)
            g.replay()
            ee[i].record(stream)
    stream.synchronize()
    med = float(np.median([s.elapsed_time(e) * 1000.0 / n_calls for s, e in zip(ss, ee)]))
    del g, ss, ee
    return med, out


def check_eq(out, a, w, sa, sw):
    m, k = a.shape
    n = w.shape[0]
    cols = torch.arange(0, min(64, n), device=a.device)
    ref = (torch.matmul(a.float(), w[cols].float().t()) * sa.reshape(m, 1) * sw.reshape(n, 1)[cols].t()).bfloat16()
    return bool(torch.equal(out[:, cols], ref))


print("\n=== 2. Narrow-N Split-K: Stage1-only vs 2-Stage vs Single-Kernel Atomic Counter ===")
for label, m, n, k in [
    ("Q/KV-A", 24, 1792, 5120),
    ("SharedDown", 24, 5120, 2304),
    ("SharedGateUp", 24, 4608, 5120),
    ("WO-B", 24, 5120, 8192),
    ("IndexerWQB", 24, 4096, 1280),
]:
    w_bytes = n * k
    n_ring = max(2, (32 * 1024 * 1024 + w_bytes - 1) // w_bytes)
    weights = [torch.randint(-8, 9, (n, k), device="cuda", dtype=torch.int8) for _ in range(n_ring)]
    sws = [torch.rand((n, 1), device="cuda", dtype=torch.float32) * 0.02 + 0.001 for _ in range(n_ring)]
    a = torch.randint(-8, 9, (m, k), device="cuda", dtype=torch.int8)
    sa = torch.rand((m, 1), device="cuda", dtype=torch.float32) * 0.02 + 0.001
    bm = 32
    print(f"\n--- {label} M={m} N={n} K={k} (SOL={w_bytes/1761e3:.1f}us, ring={n_ring}) ---")
    for (bn, bk, sk, nw, ns, wpe, cg) in [
        (64, 256, 4, 4, 2, 0, False),
        (64, 128, 4, 4, 2, 0, False),
        (64, 128, 8, 4, 2, 0, False),
        (32, 256, 4, 4, 2, 0, False),
        (32, 128, 8, 4, 2, 0, False),
        (64, 128, 4, 4, 1, 0, False),
        (64, 128, 4, 4, 2, 2, False),
        (64, 128, 4, 4, 2, 0, True),
        (32, 128, 4, 4, 2, 0, False),
    ]:
        if (k // bk) < sk:
            continue
        extra = {"matrix_instr_nonkdim": 16}
        if wpe:
            extra["waves_per_eu"] = wpe
        partial = torch.empty((sk, m, n), device="cuda", dtype=torch.int32)
        out = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
        grid1 = (triton.cdiv(m, bm) * triton.cdiv(n, bn), sk)
        grid2 = (m, triton.cdiv(n, 256))
        def run_s1():
            for w in weights:
                _sk_stage1[grid1](a, w, partial, m, n, k, BM=bm, BN=bn, BK=bk, SPLIT_K=sk, USE_CACHE_CG=cg, num_warps=nw, num_stages=ns, **extra)
            return partial
        def run_2s():
            for w, sw in zip(weights, sws):
                _sk_stage1[grid1](a, w, partial, m, n, k, BM=bm, BN=bn, BK=bk, SPLIT_K=sk, USE_CACHE_CG=cg, num_warps=nw, num_stages=ns, **extra)
                _sk_stage2[grid2](partial, sa, sw, out, m, n, SPLIT_K=sk, BLOCK_N=256, num_warps=4, num_stages=1)
            return out
        t_s1, _ = bench(run_s1, n_ring, 150)
        t_2s, o2 = bench(run_2s, n_ring, 150)
        ok2 = check_eq(o2, a, weights[-1], sa, sws[-1])

        # Single-kernel atomic counter
        ntiles = triton.cdiv(m, bm) * triton.cdiv(n, bn)
        p_tile = torch.empty((ntiles, sk, bm, bn), device="cuda", dtype=torch.int32)
        counters = [torch.zeros((ntiles,), device="cuda", dtype=torch.int32) for _ in range(n_ring)]
        def run_1k():
            for w, sw, ctr in zip(weights, sws, counters):
                _sk_single_kernel[grid1](a, w, sa, sw, p_tile, ctr, out, m, n, k, BM=bm, BN=bn, BK=bk, SPLIT_K=sk, num_warps=nw, num_stages=ns, **extra)
            return out
        t_1k, o1 = bench(run_1k, n_ring, 150)
        ok1 = check_eq(o1, a, weights[-1], sa, sws[-1])
        print(f"  bn={bn:3d} bk={bk:3d} sk={sk} w={nw} s={ns} wpe={wpe} cg={int(cg)} | s1={t_s1:6.2f}us  2stage={t_2s:6.2f}us(ok={ok2})  1kern_atom={t_1k:6.2f}us(ok={ok1})", flush=True)

print("\n=== 3. Wide-N & M=36..48 (32+16 split-M vs BM=64 + compiler knobs) ===")
for label, m, n, k in [
    ("WQ-B", 24, 32768, 1280),
    ("WQ-B", 36, 32768, 1280),
    ("WQ-B", 48, 32768, 1280),
    ("EngramWKV", 36, 25600, 6144),
    ("LMHead", 36, 129280, 5120),
    ("LMHead", 48, 129280, 5120),
    ("MarkovHead", 5, 129280, 256),
]:
    w_bytes = n * k
    n_ring = 1 if w_bytes >= 64 * 1024 * 1024 else 2
    weights = [torch.randint(-8, 9, (n, k), device="cuda", dtype=torch.int8) for _ in range(n_ring)]
    sws = [torch.rand((n, 1), device="cuda", dtype=torch.float32) * 0.02 + 0.001 for _ in range(n_ring)]
    a = torch.randint(-8, 9, (m, k), device="cuda", dtype=torch.int8)
    sa = torch.rand((m, 1), device="cuda", dtype=torch.float32) * 0.02 + 0.001
    out = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
    print(f"\n--- {label} M={m} N={n} K={k} (SOL={w_bytes/1761e3:.1f}us) ---")
    bm = 16 if m <= 16 else 32 if m <= 32 else 64
    for (bn, bk, nw, ns, wpe, kp, cg) in [
        (64, 256, 4, 2, 0, 0, False),
        (128, 256, 4, 2, 0, 0, False),
        (128, 256, 8, 2, 0, 0, False),
        (128, 128, 4, 2, 0, 0, False),
        (128, 128, 8, 2, 0, 0, False),
        (64, 256, 4, 1, 0, 0, False),
        (128, 256, 4, 1, 0, 0, False),
        (256, 256, 8, 1, 0, 0, False),
        (64, 256, 4, 2, 2, 0, False),
        (128, 256, 4, 2, 2, 0, False),
        (128, 256, 4, 2, 0, 2, False),
        (64, 256, 4, 2, 0, 0, True),
        (128, 256, 4, 2, 0, 0, True),
    ]:
        if bk > k:
            continue
        extra = {"matrix_instr_nonkdim": 16}
        if wpe:
            extra["waves_per_eu"] = wpe
        if kp:
            extra["kpack"] = kp
        grid = (triton.cdiv(m, bm) * triton.cdiv(n, bn),)
        def run_c():
            for w, sw in zip(weights, sws):
                _sk1_kernel[grid](a, w, sa, sw, out, m, n, k, BM=bm, BN=bn, BK=bk, USE_CACHE_CG=cg, num_warps=nw, num_stages=ns, **extra)
            return out
        try:
            t, o = bench(run_c, n_ring, 150)
            ok = check_eq(o, a, weights[-1], sa, sws[-1])
            print(f"  sk1 bm={bm} bn={bn:3d} bk={bk:3d} w={nw} s={ns} wpe={wpe} kp={kp} cg={int(cg)} -> {t:7.2f}us (ok={ok})", flush=True)
        except Exception as exc:
            print(f"  [skip bn={bn} bk={bk} w={nw} s={ns} wpe={wpe} kp={kp}] {exc}", flush=True)

    if 32 < m <= 48:
        for (bn, bk, nw, ns) in [(64, 256, 4, 2), (128, 256, 4, 2), (128, 256, 8, 2), (128, 128, 4, 2)]:
            grid = (triton.cdiv(n, bn),)
            def run_48():
                for w, sw in zip(weights, sws):
                    _sk1_48_kernel[grid](a, w, sa, sw, out, m, n, k, BN=bn, BK=bk, num_warps=nw, num_stages=ns, matrix_instr_nonkdim=16)
                return out
            t, o = bench(run_48, n_ring, 150)
            ok = check_eq(o, a, weights[-1], sa, sws[-1])
            print(f"  32+16 bn={bn:3d} bk={bk:3d} w={nw} s={ns} -> {t:7.2f}us (ok={ok})", flush=True)
