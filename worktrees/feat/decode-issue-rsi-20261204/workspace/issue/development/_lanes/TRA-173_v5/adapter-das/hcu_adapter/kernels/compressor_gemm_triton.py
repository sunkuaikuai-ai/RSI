# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""DSV4.1 compressor GEMM with an optional prebuilt hipBLASLt prefill binding."""
from functools import lru_cache
import os

import torch
import triton
import triton.language as tl


@triton.jit
def _bf16_fp32_splitk_kernel(
    A_ptr, B_ptr, P_ptr,
    M, N: tl.constexpr, K: tl.constexpr,
    stride_am, stride_bk, stride_bn,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_k = tl.program_id(2)
    offs_m = (pid_m * BM + tl.arange(0, BM)).to(tl.int64)
    offs_n = (pid_n * BN + tl.arange(0, BN)).to(tl.int64)
    offs_k = tl.arange(0, BK).to(tl.int64)
    m_mask = offs_m < M
    k_per_split = K // SPLIT_K
    k_start = pid_k * k_per_split
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    a_ptrs = A_ptr + offs_m[:, None] * stride_am + (k_start + offs_k[None, :])
    b_ptrs = B_ptr + (k_start + offs_k[:, None]) * stride_bk + offs_n[None, :] * stride_bn
    for _ in range(0, k_per_split, BK):
        a = tl.load(a_ptrs, mask=m_mask[:, None], other=0.0)
        b = tl.load(b_ptrs)
        acc = tl.dot(a, b, acc=acc)
        a_ptrs += BK
        b_ptrs += BK * stride_bk
    p_ptrs = P_ptr + (pid_k.to(tl.int64) * M + offs_m[:, None]) * N + offs_n[None, :]
    tl.store(p_ptrs, acc, mask=m_mask[:, None])


@triton.jit
def _splitk_reduce_fp32_kernel(
    P_ptr, C_ptr, M, N: tl.constexpr, SPLIT_K: tl.constexpr, BN: tl.constexpr,
):
    pid_m = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1)
    offs_n = pid_n * BN + tl.arange(0, BN)
    acc = tl.zeros((BN,), dtype=tl.float32)
    for k in tl.static_range(SPLIT_K):
        acc += tl.load(P_ptr + (k * M + pid_m) * N + offs_n)
    tl.store(C_ptr + pid_m * N + offs_n, acc)


@triton.jit
def _bf16_fp32_prefill_kernel(
    A_ptr, B_ptr, C_ptr,
    M, N: tl.constexpr, K: tl.constexpr,
    stride_am, stride_bk, stride_bn, stride_cm,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BM)
    num_pid_n = N // BN
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m
    offs_m = pid_m.to(tl.int64) * BM + tl.arange(0, BM).to(tl.int64)
    offs_n = pid_n.to(tl.int64) * BN + tl.arange(0, BN).to(tl.int64)
    offs_k = tl.arange(0, BK).to(tl.int64)
    m_mask = offs_m < M
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    a_ptrs = A_ptr + offs_m[:, None] * stride_am + offs_k[None, :]
    b_ptrs = B_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn
    for _ in range(0, K, BK):
        a = tl.load(a_ptrs, mask=m_mask[:, None], other=0.0)
        b = tl.load(b_ptrs)
        acc = tl.dot(a, b, acc=acc)
        a_ptrs += BK
        b_ptrs += BK * stride_bk
    c_ptrs = C_ptr + offs_m[:, None] * stride_cm + offs_n[None, :]
    tl.store(c_ptrs, acc, mask=m_mask[:, None])


def _batch_invariant_enabled():
    try:
        import vllm.envs as envs
        if getattr(envs, 'VLLM_BATCH_INVARIANT', False):
            return True
    except ImportError:
        pass
    raw = os.getenv('VLLM_BATCH_INVARIANT', '0').strip().lower()
    return raw not in ('', '0', 'false', 'no', 'off')


def supported(x, weight):
    """Admit gfx938 compressor shapes (0 < M <= 32768, K=5120, N in {512, 1024})."""
    if (_batch_invariant_enabled()
            or not isinstance(x, torch.Tensor) or not isinstance(weight, torch.Tensor)
            or torch.is_grad_enabled() or torch.is_autocast_enabled('cuda')
            or x.ndim != 2 or weight.ndim != 2
            or x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16
            or not x.is_cuda or weight.device != x.device
            or not x.is_contiguous() or not weight.is_contiguous()
            or not 0 < x.shape[0] <= 32768
            or x.shape[1] != 5120 or weight.shape[1] != 5120
            or weight.shape[0] not in (512, 1024)):
        return False
    props = torch.cuda.get_device_properties(x.device)
    return (torch.version.hip is not None
            and props.gcnArchName.split(':')[0] == 'gfx938')


@lru_cache(maxsize=1)
def _hipblaslt_module():
    try:
        import hcu_tra173_bf16_fp32_lt as binding
    except ModuleNotFoundError as exc:
        if exc.name != 'hcu_tra173_bf16_fp32_lt':
            raise
        return None
    # The original extension keeps one handle per host thread. Restrict its
    # use to one device per worker, including when callers switch devices.
    return torch.cuda.current_device(), binding


def _prefill_hipblaslt(x, weight):
    if os.getenv('VLLM_USE_LINEAR_BF16_FP32_USE_BLASLT', '1').strip().lower() in ('0', 'off', 'false', 'no'):
        return None
    if torch.compiler.is_compiling() or torch.cuda.is_current_stream_capturing():
        return None
    provider = _hipblaslt_module()
    if provider is None or provider[0] != x.device.index or x.device.index != torch.cuda.current_device():
        return None
    if x.is_neg() or weight.is_neg():
        return None
    return provider[1].linear_bf16_fp32(x, weight)


def bf16_to_fp32_mm(x, weight):
    """Compute ``torch.mm(x, weight.T, out_dtype=torch.float32)`` with FP32 accumulation."""
    if not supported(x, weight):
        raise ValueError('Unsupported compressor BF16->FP32 GEMM contract')
    m, k = x.shape
    n = weight.shape[0]
    if m <= 256:
        bm, bn, bk = 32, 64, 64
        split_k = 8 if (m <= 64 or (n == 512 and m <= 128)) else 4
        part = torch.empty((split_k, m, n), dtype=torch.float32, device=x.device)
        out = torch.empty((m, n), dtype=torch.float32, device=x.device)
        _bf16_fp32_splitk_kernel[(triton.cdiv(m, bm), n // bn, split_k)](
            x, weight, part, m, n, k,
            x.stride(0), 1, weight.stride(0),
            BM=bm, BN=bn, BK=bk, SPLIT_K=split_k,
            num_warps=4, matrix_instr_nonkdim=16,
        )
        _splitk_reduce_fp32_kernel[(m, n // 128)](
            part, out, m, n, SPLIT_K=split_k, BN=128, num_warps=2,
        )
        return out
    with torch.cuda.device(x.device):
        result = _prefill_hipblaslt(x, weight)
        if result is not None:
            return result
    bm, bn, bk, group_m = 128, 128, 64, 8
    out = torch.empty((m, n), dtype=torch.float32, device=x.device)
    _bf16_fp32_prefill_kernel[(triton.cdiv(m, bm) * (n // bn),)](
        x, weight, out, m, n, k,
        x.stride(0), 1, weight.stride(0), out.stride(0),
        BM=bm, BN=bn, BK=bk, GROUP_SIZE_M=group_m,
        num_warps=8, num_stages=2, matrix_instr_nonkdim=16,
    )
    return out
