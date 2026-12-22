# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Framework-free LightOp implementation of tensor/token-channel scaled MM."""
from __future__ import annotations

import os

import torch


# TP1 DSV4.1 Flash target decode, in (N, K) order.
DSV41_DECODE_W8A8_SHAPES = frozenset({
    (1792, 5120),   # fused wq_a + wkv
    (32768, 1280),  # attention wq_b
    (4096, 1280),   # indexer wq_b
    (5120, 8192),   # wo_b
    (4608, 5120),   # shared gate_up
    (5120, 2304),   # shared down
    (25600, 6144),  # Engram wkv
})
DSV41_DECODE_W8A8_BUCKETS = (
    6, 12, 18, 24, 30, 36, 42, 48, 60, 72, 84, 96, 108, 120, 144, 168, 192,
    216, 240, 252,
)
_DECODE_BMM_CONFIGS = ({"MODE": 0}, {"MODE": 1})


def decode_w8a8_policy():
    """Read the worker policy when dispatching or recording a new graph."""
    if os.getenv("HCU_DSV41_DECODE_LIGHTOP_W8A8") != "1":
        return None
    return os.getenv("HCU_DSV41_DECODE_LIGHTOP_W8A8_BMM_MODE", "auto")


def try_decode_w8a8(A, B, As, Bs, *, bmm):
    """Called with admitted gfx938 INT8/BF16 operands on the current device."""
    policy = decode_w8a8_policy()
    if policy is None or bmm is None:
        return None
    m, k = A.shape
    n = B.shape[1]
    if (m not in DSV41_DECODE_W8A8_BUCKETS
            or (n, k) not in DSV41_DECODE_W8A8_SHAPES
            or As.shape != (m, 1) or Bs.shape not in ((n,), (n, 1))
            or not As.is_contiguous() or not Bs.is_contiguous()
            or any(t.storage_offset() for t in (A, B, As, Bs))):
        return None

    if policy == "auto":
        # Both kernels tile M in groups of 16. Prefer the narrower N tile
        # when a 128-wide tile would launch fewer than 64 CTAs.
        mode = int(((m + 15) // 16) * (n // 128) >= 64)
    elif policy in ("0", "1"):
        mode = int(policy)
    else:
        return None

    # LightOp's head axis is the BMM batch axis. One head maps dense CT
    # operands to this ABI with views and leaves all quantization upstream.
    output = bmm(
        A.unsqueeze(1), B.t().unsqueeze(0), As.unsqueeze(1), Bs.view(1, n, 1),
        dtype=torch.bfloat16, config=_DECODE_BMM_CONFIGS[mode],
    )
    if output.shape != (m, 1, n) or output.dtype != torch.bfloat16 or output.device != A.device:
        raise RuntimeError("LightOp Decode BMM returned incompatible shape/dtype/device")
    return output.view(m, n)


def _scale_shape(scale, count):
    return (scale.ndim <= 2 and (scale.numel() == 1 or scale.shape == (count,)
                                 or scale.shape == (count, 1)))


def supported(A, B, As, Bs, out_dtype, bias, architecture):
    """Metadata-only vendor admission; unsupported contracts stay upstream."""
    if architecture not in ('gfx936', 'gfx938'):
        return False
    allowed = (torch.int8, torch.float8_e4m3fn) if architecture == 'gfx938' else (torch.int8,)
    if A.dtype not in allowed or B.dtype != A.dtype or A.ndim != 2 or B.ndim != 2:
        return False
    m, k = A.shape
    n = B.shape[1]
    if not m or not n or not k or k != B.shape[0]:
        return False
    if (architecture != 'gfx938' or A.dtype != torch.int8) and (k % 16 or n % 16):
        return False
    if not A.is_cuda or B.device != A.device or not A.is_contiguous() or not B.t().is_contiguous():
        return False
    if out_dtype not in (torch.float16, torch.bfloat16):
        return False
    if (As.dtype != torch.float32 or Bs.dtype != torch.float32
            or As.device != A.device or Bs.device != A.device
            or not _scale_shape(As, m) or not _scale_shape(Bs, n)):
        return False
    return (bias is None or (bias.dtype == out_dtype and bias.device == A.device
                            and bias.shape == (n,) and bias.is_contiguous()))


def scaled_mm(A, B, As, Bs, out_dtype, bias, *, gemm):
    """Caller checks admission. Expand scalar scales without host synchronization."""
    m, k = A.shape
    n = B.shape[1]
    sa = As.reshape(-1, 1).expand(m, 1).contiguous()
    sb = Bs.reshape(-1, 1).expand(n, 1).contiguous()
    status, out = gemm(A, B.t(), sa, sb, m, n, k, 'NT', out_dtype, bias)
    if status is not True:
        raise RuntimeError('LightOp scaled-MM reported failure')
    if (not isinstance(out, torch.Tensor) or out.shape not in ((m,n), (1,m,n))
            or out.dtype != out_dtype or out.device != A.device):
        raise RuntimeError('LightOp scaled-MM returned incompatible shape/dtype/device')
    return out.view(m, n)
