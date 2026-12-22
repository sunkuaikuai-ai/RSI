# SPDX-License-Identifier: Apache-2.0
"""Clamped BF16 SwiGLU with the consuming linear's token INT8 convention."""
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _silu_clamp_int8(X, Q, S, K: tl.constexpr, BLOCK: tl.constexpr,
                     MODE: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    gate = tl.load(X + row * (2 * K) + col, col < K, other=0).to(tl.float32)
    up = tl.load(X + row * (2 * K) + K + col, col < K, other=0).to(tl.float32)
    gate = tl.minimum(gate, 10.).to(tl.bfloat16).to(tl.float32)
    up = tl.maximum(-10., tl.minimum(10., up))
    silu = (gate / (1. + tl.exp(-gate))).to(tl.bfloat16).to(tl.float32)
    value = (silu * up).to(tl.bfloat16).to(tl.float32)
    maximum = tl.max(tl.where(value == value, tl.abs(value), 0.), 0)
    if MODE == "token":
        maximum = tl.maximum(maximum, 1.e-10)
    inv = tl.where(maximum == 0., 0., 127. / maximum)
    rounded = libdevice.nearbyint(value * inv)
    if MODE != "token":
        unordered = -128. if MODE == "smooth" else 0.
        rounded = tl.where(rounded == rounded, rounded, unordered)
        rounded = tl.minimum(127., tl.maximum(-128., rounded))
    tl.store(Q + row * K + col, rounded.to(tl.int8), col < K)
    tl.store(S + row, maximum / 127.)


def silu_clamp_per_token_quant_int8(x, *, mode):
    """Return packed codes and [M,1] scales. Clamp=10, alpha=1, beta=0.

    core and smooth represent native CT and its smooth=1 LightOp bridge.
    token represents the public LightOp token quantizer with its scale floor.
    """
    if (not x.is_cuda or x.dtype != torch.bfloat16 or x.ndim != 2
            or not x.is_contiguous() or not 0 < x.shape[1] <= 16384
            or x.shape[1] % 2 or mode not in ("core", "smooth", "token")):
        raise ValueError("expected contiguous BF16 [M,2K] and a known quantizer")
    m, width = x.shape
    k = width // 2
    q = torch.empty((m, k), dtype=torch.int8, device=x.device)
    scale = torch.empty((m, 1), dtype=torch.float32, device=x.device)
    if m:
        _silu_clamp_int8[(m,)](x, q, scale, k, triton.next_power_of_2(k), mode,
                               num_warps=4, num_stages=1, enable_fp_fusion=False)
    return q, scale
