# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Q/KV RMSNorm with the BF16 Q boundary fused with symmetric dynamic-token INT8.

Exact INT8 twin of qkv_norm_token_fp8_triton.py: matches
fused_q_kv_rmsnorm -> BF16 -> scaled_int8_quant(symmetric=True) bit-for-bit
on gfx938 (0 differing bytes on Q int8, FP32 scales, and KV BF16).
"""
import math

import torch
import triton
import triton.language as tl


@triton.jit
def _qkv_norm_token_int8(X, QW, KW, Q, S, KV,
                         STRIDE: tl.constexpr, Q_SIZE: tl.constexpr,
                         KV_SIZE: tl.constexpr, EPS: tl.constexpr,
                         BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    task = tl.program_id(1)
    col = tl.arange(0, BLOCK)
    if task == 0:
        size = Q_SIZE
        source = X + row * STRIDE
        weight = QW
    else:
        size = KV_SIZE
        source = X + row * STRIDE + Q_SIZE
        weight = KW
    mask = col < size
    gamma = tl.load(weight + col, mask=mask, other=0.0).to(tl.float32)
    value = tl.load(source + col, mask=mask, other=0.0).to(tl.float32)
    variance = tl.sum(value * value, axis=0) / size
    inverse = tl.rsqrt(variance + EPS)
    normalized = (value * inverse * gamma).to(tl.bfloat16)
    if task == 0:
        bf = normalized.to(tl.float32)
        amax = tl.max(tl.where(mask, tl.abs(bf), 0.0), axis=0)
        scale = tl.div_rn(amax, 127.0)
        inv_scale = tl.where(amax == 0.0, 0.0, tl.div_rn(127.0, amax))
        # IEEE round-to-nearest-even matches std::nearbyint in scaled_quant.cu.
        rounded = tl.extra.hip.libdevice.rint(bf * inv_scale)
        clamped = tl.minimum(tl.maximum(rounded, -128.0), 127.0).to(tl.int8)
        tl.store(Q + row * Q_SIZE + col, clamped, mask=mask)
        tl.store(S + row, scale)
    else:
        tl.store(KV + row * KV_SIZE + col, normalized, mask=mask)


def supported(x, q_weight, kv_weight, eps):
    if (not all(isinstance(t, torch.Tensor) for t in (x, q_weight, kv_weight))
            or torch.is_grad_enabled() or torch.is_autocast_enabled('cuda')
            or x.ndim != 2 or x.dtype != torch.bfloat16 or x.device.type != 'cuda'
            or x.stride(1) != 1 or x.stride(0) < x.shape[1]
            or q_weight.ndim != 1 or kv_weight.ndim != 1
            or q_weight.dtype not in (torch.bfloat16, torch.float32)
            or kv_weight.dtype not in (torch.bfloat16, torch.float32)
            or not q_weight.is_contiguous() or not kv_weight.is_contiguous()
            or q_weight.device != x.device or kv_weight.device != x.device
            or x.shape[1] != q_weight.numel() + kv_weight.numel()
            or not 0 < q_weight.numel() <= 8192 or not 0 < kv_weight.numel() <= 8192
            or not isinstance(eps, (int, float)) or not math.isfinite(eps) or eps <= 0):
        return False
    props = torch.cuda.get_device_properties(x.device)
    return (torch.version.hip is not None
            and props.gcnArchName.split(':')[0] == 'gfx938')


def norm_quantize_int8(x, q_weight, kv_weight, eps):
    if not supported(x, q_weight, kv_weight, eps):
        raise ValueError('Unqualified Q/KV BF16 RMSNorm token-INT8 contract')
    m = x.shape[0]
    q_size = q_weight.numel()
    kv_size = kv_weight.numel()
    q = torch.empty((m, q_size), device=x.device, dtype=torch.int8)
    scales = torch.empty((m, 1), device=x.device, dtype=torch.float32)
    kv = torch.empty((m, kv_size), device=x.device, dtype=torch.bfloat16)
    block = triton.next_power_of_2(max(q_size, kv_size))
    if m:
        _qkv_norm_token_int8[(m, 2)](
            x, q_weight, kv_weight, q, scales, kv, x.stride(0), q_size, kv_size,
            float(eps), block, num_warps=8 if block >= 2048 else 4)
    return q, scales, kv
