# SPDX-License-Identifier: Apache-2.0
"""64-CU full-occupancy Split-K BF16->FP32 router projection on gfx938.

Computes ``a @ w.T -> FP32`` for contiguous BF16 ``a[M, 5120]`` and
``w[384, 5120]`` across all Decode capture buckets ``0 <= M <= 256``.
Stage 1 partitions K across CTAs to saturate all 64 CUs on gfx938; Stage 2
reduces partials in fixed deterministic ``0 .. SPLIT_K - 1`` order with zero
atomics. Intermediate workspace allocation is captured inside the HIP Graph
memory pool so replay performs zero dynamic allocations.

Only qualified shapes / dtypes / devices use this implementation; consumers
retain their original fallback path for everything else.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

_EXPERTS = 384
_HIDDEN = 5120
_MAX_TOKENS = 256


@triton.jit
def _router_splitk_stage1_kernel(
    A,
    W,
    P,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    SPLIT_K: tl.constexpr,
    SWIZZLE_ORDER: tl.constexpr,
):
    if SWIZZLE_ORDER == 0:
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        pid_k = tl.program_id(2)
    else:
        pid_k = tl.program_id(0)
        pid_n = tl.program_id(1)
        pid_m = tl.program_id(2)

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)

    k_per_split: tl.constexpr = K // SPLIT_K
    k_start = pid_k * k_per_split
    acc = tl.zeros((BM, BN), dtype=tl.float32)

    a_ptrs = A + rm[:, None].to(tl.int64) * K + (k_start + rk)[None, :]
    w_ptrs = W + rn[None, :].to(tl.int64) * K + (k_start + rk)[:, None]
    m_mask = rm[:, None] < M

    for _ in tl.range(0, k_per_split // BK):
        a = tl.load(a_ptrs, mask=m_mask, other=0.0)
        b = tl.load(w_ptrs)
        acc = tl.dot(a, b, acc)
        a_ptrs += BK
        w_ptrs += BK

    p_base = P + pid_k.to(tl.int64) * M * N
    tl.store(p_base + rm[:, None].to(tl.int64) * N + rn[None, :], acc, mask=m_mask)


@triton.jit
def _router_splitk_reduce_kernel(
    P,
    Y,
    total,
    SPLIT_K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = off < total
    acc = tl.load(P + off, mask=mask, other=0.0)
    for sk in tl.static_range(1, SPLIT_K):
        acc += tl.load(P + sk * total + off, mask=mask, other=0.0)
    tl.store(Y + off, acc, mask=mask)


def _select_splitk_config(m: int) -> tuple[int, int, int, int, int, int, int]:
    """Return (BM, BN, BK, SPLIT_K, num_warps, num_stages, swizzle_order).

    Tuned on gfx938 (BW1100, 64 CUs) for 40-layer cold-L2 HIP Graph replay.
    """
    if m <= 16:
        return (16, 16, 128, 10, 2, 2, 0)
    if m <= 32:
        return (32, 16, 128, 8, 2, 2, 0)
    if m <= 64:
        return (64, 32, 128, 10, 4, 2, 1)
    if m <= 128:
        return (64, 64, 128, 10, 8, 2, 0)
    return (64, 64, 128, 5, 4, 2, 1)


def supported(a: torch.Tensor, w: torch.Tensor) -> bool:
    if (
        not isinstance(a, torch.Tensor)
        or not isinstance(w, torch.Tensor)
        or torch.is_grad_enabled()
        or torch.is_autocast_enabled("cuda")
        or a.ndim != 2
        or w.ndim != 2
        or a.device.type != "cuda"
        or a.device != w.device
        or a.dtype != torch.bfloat16
        or w.dtype != torch.bfloat16
        or not a.is_contiguous()
        or not w.is_contiguous()
        or a.shape[1] != _HIDDEN
        or tuple(w.shape) != (_EXPERTS, _HIDDEN)
        or not (0 <= a.shape[0] <= _MAX_TOKENS)
    ):
        return False
    return (
        torch.version.hip is not None
        and torch.cuda.get_device_properties(a.device).gcnArchName.split(":")[0]
        == "gfx938"
    )


def project_splitk_partials(
    a: torch.Tensor,
    w: torch.Tensor,
) -> tuple[torch.Tensor, int]:
    """Run Stage 1 Split-K projection and return ``(partials[SPLIT_K, M, 384], SPLIT_K)``."""
    if not supported(a, w):
        raise ValueError("Unqualified BF16 FP32 router projection contract")
    m, k = a.shape
    n = w.shape[0]
    bm, bn, bk, split_k, num_warps, num_stages, swizzle = _select_splitk_config(m)
    partials = torch.empty((split_k, m, n), device=a.device, dtype=torch.float32)
    if m:
        grid = (
            (triton.cdiv(m, bm), n // bn, split_k)
            if swizzle == 0
            else (split_k, n // bn, triton.cdiv(m, bm))
        )
        _router_splitk_stage1_kernel[grid](
            a,
            w,
            partials,
            m,
            n,
            k,
            bm,
            bn,
            bk,
            split_k,
            swizzle,
            num_warps=num_warps,
            num_stages=num_stages,
            matrix_instr_nonkdim=16,
            kpack=2,
        )
    return partials, split_k


def project(a: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    if not supported(a, w):
        raise ValueError("Unqualified BF16 FP32 router projection contract")
    m, _ = a.shape
    n = w.shape[0]
    if m == 0:
        return torch.empty((0, n), device=a.device, dtype=torch.float32)
    from .router_hip import try_project as _hip_router_project

    hip_out = _hip_router_project(a, w)
    if hip_out is not None:
        return hip_out
    partials, split_k = project_splitk_partials(a, w)
    y = torch.empty((m, n), device=a.device, dtype=torch.float32)
    total = m * n
    reduce_block = 512
    _router_splitk_reduce_kernel[(triton.cdiv(total, reduce_block),)](
        partials,
        y,
        total,
        split_k,
        reduce_block,
        num_warps=4,
    )
    return y
