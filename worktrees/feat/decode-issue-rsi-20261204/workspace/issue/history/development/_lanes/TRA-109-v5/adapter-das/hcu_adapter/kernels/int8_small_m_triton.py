# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Exact small-M and Split-K channel-INT8 Triton GEMM for gfx938 (BW1100).

All integer dot products accumulate in INT32, and Split-K sums partial INT32
tiles before a single FP32 token/channel rescale and BF16 cast, preserving
bit-exact integer reduction parity (max_abs_err == 0).
"""
from __future__ import annotations

import torch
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

    stride_s = tl.full((), 1, tl.int64) * M * N
    base = row.to(tl.int64) * N + offs_n.to(tl.int64)
    acc = tl.zeros((BLOCK_N,), dtype=tl.int32)
    for s in tl.static_range(SPLIT_K):
        acc += tl.load(partial_ptr + s * stride_s + base, mask=mask_n, other=0)
    sa = tl.load(sa_ptr + row).to(tl.float32)
    sw = tl.load(sw_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    c = (acc.to(tl.float32) * sa * sw).to(tl.bfloat16)
    tl.store(out_ptr + base, c, mask=mask_n)


# Shapes where Triton strictly beats hipBLASLt at small M on gfx938 (BW1100).
_WIDE_SHAPES = frozenset((
    (32768, 1280),   # WQ-B
    (25600, 6144),   # Engram WKV
    (129280, 5120),  # LM Head
    (129280, 256),   # DSpark Markov Head
))


def prefers_triton_small_m(m: int, n: int, k: int) -> bool:
    """True when this exact Triton kernel beats hipBLASLt in cold-L2 graph replay."""
    if not (1 <= m <= 48):
        return False
    shape = (n, k)
    if shape in _WIDE_SHAPES:
        return True
    if shape == (4096, 1280) and 33 <= m <= 48:
        return True
    return False


def select_config(m: int, n: int, k: int) -> tuple[int, int, int, int, int, int] | None:
    """Return (bm, bn, bk, split_k, num_warps, num_stages) for admitted small-M shapes."""
    if not (1 <= m <= 48):
        return None
    bm = 16 if m <= 16 else 32 if m <= 32 else 64
    shape = (n, k)
    if shape == (32768, 1280):  # WQ-B
        if bm == 16:
            return (16, 128, 256, 1, 4, 2)
        if bm == 32:
            return (32, 64, 256, 1, 4, 2)
        return (64, 128, 128, 1, 4, 2)
    if shape == (25600, 6144):  # Engram WKV
        return (bm, 128, 256, 1, 4, 1 if bm == 64 else 2)
    if shape == (129280, 5120):  # LM Head
        return (bm, 128, 256, 1, 4, 1 if bm == 64 else 2)
    if shape == (129280, 256):  # DSpark Markov Head
        return (bm, 128 if bm == 16 else 64, 128, 1, 4, 1)
    if shape == (1792, 5120):  # Q/KV-A (fast Split-K fallback)
        return (bm, 64, 256, 4, 4, 2)
    if shape in ((5120, 8192), (4608, 5120), (5120, 2304)):  # WO-B, Shared Gate/Up, Shared Down
        return (bm, 64, 128, 4, 4, 2)
    if shape == (4096, 1280):  # Indexer WQ-B
        return (bm, 32, 256, 1, 4, 2)
    return None


def try_small_m_scaled_mm(
    a: torch.Tensor,
    w: torch.Tensor,
    sa: torch.Tensor,
    sw: torch.Tensor,
) -> torch.Tensor | None:
    """Run exact small-M INT8 GEMM for a[M, K], w[N, K] -> BF16 [M, N], or None."""
    if (
        not isinstance(a, torch.Tensor)
        or not isinstance(w, torch.Tensor)
        or not isinstance(sa, torch.Tensor)
        or not isinstance(sw, torch.Tensor)
        or not a.is_cuda
        or a.dtype != torch.int8
        or w.dtype != torch.int8
        or a.ndim != 2
        or w.ndim != 2
        or not a.is_contiguous()
        or not w.is_contiguous()
        or w.device != a.device
        or sa.dtype != torch.float32
        or sw.dtype != torch.float32
        or sa.device != a.device
        or sw.device != a.device
        or not sa.is_contiguous()
        or not sw.is_contiguous()
    ):
        return None
    m, k = a.shape
    n = w.shape[0]
    if w.shape[1] != k or sa.numel() != m or sw.numel() != n:
        return None
    cfg = select_config(m, n, k)
    if cfg is None:
        return None
    bm, bn, bk, split_k, num_warps, num_stages = cfg
    out = torch.empty((m, n), device=a.device, dtype=torch.bfloat16)
    if split_k == 1:
        grid = (triton.cdiv(m, bm) * triton.cdiv(n, bn),)
        _int8_gemm_single_k[grid](
            a, w, sa, sw, out, m, n, k,
            BM=bm, BN=bn, BK=bk,
            num_warps=num_warps, num_stages=num_stages,
            matrix_instr_nonkdim=16,
        )
        return out
    partial = torch.empty((split_k, m, n), device=a.device, dtype=torch.int32)
    grid1 = (triton.cdiv(m, bm) * triton.cdiv(n, bn), split_k)
    _int8_gemm_splitk_stage1[grid1](
        a, w, partial, m, n, k,
        BM=bm, BN=bn, BK=bk, SPLIT_K=split_k,
        num_warps=num_warps, num_stages=num_stages,
        matrix_instr_nonkdim=16,
    )
    block_red = 256 if n >= 256 else 128
    grid2 = (m, triton.cdiv(n, block_red))
    _int8_gemm_splitk_stage2[grid2](
        partial, sa, sw, out, m, n,
        SPLIT_K=split_k, BLOCK_N=block_red,
        num_warps=4, num_stages=1,
    )
    return out
