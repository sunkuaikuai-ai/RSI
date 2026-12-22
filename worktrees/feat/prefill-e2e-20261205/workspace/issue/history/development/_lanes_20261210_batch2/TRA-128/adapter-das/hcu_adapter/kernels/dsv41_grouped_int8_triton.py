# SPDX-License-Identifier: Apache-2.0
"""Grouped channel-INT8 output projection for gfx938."""
import os
from functools import lru_cache

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from .indexer_topk_post_triton import _supported_device


@triton.jit
def _grouped_int8(codes, weight, row_scale, channel_scale, out, rows,
                  pitch: tl.constexpr, groups: tl.constexpr, rank: tl.constexpr,
                  width: tl.constexpr, bm: tl.constexpr, bn: tl.constexpr, bk: tl.constexpr):
    m = tl.program_id(0) * bm + tl.arange(0, bm)
    n = tl.program_id(1) * bn + tl.arange(0, bn)
    group = tl.program_id(2)
    k = tl.arange(0, bk)
    a = codes + (m[:, None] * groups + group) * pitch + k[None, :]
    b = weight + (group * rank + n[None, :]) * width + k[:, None]
    acc = tl.full((bm, bn), 0, tl.int32)
    for tile in range(tl.cdiv(width, bk)):
        live_k = (width % bk == 0) | (tile * bk + k < width)
        live_n = (rank % bn == 0) | (n < rank)
        av = tl.load(a, (m[:, None] < rows) & live_k[None, :], other=0)
        bv = tl.load(b, live_k[:, None] & live_n[None, :], other=0)
        acc = tl.dot(av, bv, acc)
        a += bk
        b += bk
    xs = tl.load(row_scale + m * groups + group, m < rows, other=0)
    ws = tl.load(channel_scale + group * rank + n, (rank % bn == 0) | (n < rank), other=0)
    v = acc.to(tl.float32) * xs[:, None] * ws[None, :]
    tl.store(out + (m[:, None] * groups + group) * rank + n[None, :], v,
             (m[:, None] < rows) & ((rank % bn == 0) | (n < rank))[None, :])


@lru_cache(maxsize=1)
def _quantizer():
    try:
        from lightop._lmslim_native.layers.gemm.int8_utils import _per_token_quant_int8
    except ImportError:
        return None
    if (not isinstance(_per_token_quant_int8, triton.runtime.JITFunction)
            or _per_token_quant_int8.arg_names != ['x_ptr', 'xq_ptr', 'scale_ptr', 'stride_x',
                                                   'stride_xq', 'N', 'BLOCK']):
        return None
    return _per_token_quant_int8


def supports_grouped_projection(device):
    return device.type == 'cuda' and _supported_device(device.index)


_FAST_WO_A = os.getenv('HCU_DSV41_WO_A_INT8_FAST', '1') == '1'


@triton.jit
def _wo_a_quant(x, codes, scales, x_pitch: tl.constexpr, pitch: tl.constexpr):
    row = tl.program_id(0)
    k = tl.arange(0, 4096)
    values = tl.load(x + row * x_pitch + k).to(tl.float32)
    peak = tl.maximum(tl.max(tl.abs(values), 0), 1e-10)
    tl.store(codes + row * pitch + k, libdevice.nearbyint(values * (127 / peak)).to(tl.int8))
    tl.store(scales + row, peak / 127)


def _wo_a_quantize(x, codes, scales):
    warps = 1 if x.shape[0] == 64 else 2
    _wo_a_quant[(x.shape[0] * 8,)](x, codes, scales, x.stride(1), codes.shape[1],
                                    num_warps=warps, num_stages=1)


def _wo_a_gemm(codes, weight, scales, channel_scale, out):
    rows = out.shape[0]
    if rows == 64:
        bm, bn, bk, warps = 64, 64, 256, 4
    elif rows < 2048 and rows % 512:
        # Partial prefill chunks leave too few independent 256x256 tiles.
        bm, bn, bk, warps = 128, 128, 128, 8
    else:
        bm, bn, bk, warps = 256, 256, 128, 16
    _grouped_int8[(triton.cdiv(rows, bm), 1024 // bn, 8)](
        codes, weight, scales, channel_scale, out, rows, codes.shape[1],
        8, 1024, 4096, bm, bn, bk, num_warps=warps, num_stages=2, matrix_instr_nonkdim=16)


def _try_projection(x, weight, scale, *, cached_prefix):
    if not x.is_cuda or x.ndim != 3 or x.shape[1:] != (8, 4096):
        return None
    rows = x.shape[0]
    fast = (_FAST_WO_A and (rows == 64 or 512 <= rows <= 8192)
            and x.stride(2) == 1 and x.stride(1) in (4096, 4160)
            and x.stride(0) == 8 * x.stride(1) and not x.is_neg())
    if not fast and not (cached_prefix and 128 <= rows <= 16384 and x.is_contiguous()):
        return None
    if (x.dtype != torch.bfloat16 or weight.shape != (8192, 4096)
            or weight.dtype != torch.int8 or not weight.is_contiguous()
            or scale.shape != (8192, 1) or scale.dtype != torch.float32 or not scale.is_contiguous()
            or x.device != weight.device or x.device != scale.device
            or not _supported_device(x.device.index)):
        return None
    quantize = _quantizer()
    if quantize is None:
        return None
    # The 64-byte pad breaks the 32 KiB row stride on full prefill batches.
    pitch = 4160 if rows >= 2048 else 4096
    scales = torch.empty(rows * 8, dtype=torch.float32, device=x.device)
    out = x.new_empty((rows, 8, 1024))
    codes = torch.empty((rows * 8, pitch), dtype=torch.int8, device=x.device)
    if fast:
        _wo_a_quantize(x, codes, scales)
        _wo_a_gemm(codes, weight, scales, scale, out)
        return out
    quantize[(rows * 8,)](x, codes, scales, 4096, pitch, 4096, 4096,
                          num_warps=8, num_stages=1)
    # For exactly one 128-row block, a narrower output tile increases
    # parallelism and the longer reduction tile reduces loop iterations.
    bn, bk = (128, 128) if rows == 128 else (256, 64)
    _grouped_int8[(triton.cdiv(rows, 128), triton.cdiv(1024, bn), 8)](
        codes, weight, scales, scale, out, rows, pitch, 8, 1024, 4096, 128, bn, bk,
        num_warps=8, matrix_instr_nonkdim=16)
    return out


def try_grouped_projection(x, weight, scale):
    return _try_projection(x, weight, scale, cached_prefix=True)


def grouped_projection(x, weight, scale):
    if _FAST_WO_A:
        result = _try_projection(x, weight, scale, cached_prefix=False)
        if result is not None:
            return result

    from lightop.quant import per_token_quant_int8

    rows, groups, width = x.shape
    rank = weight.shape[0] // groups
    result = x.new_empty((rows, groups, rank))
    if rows:
        codes, scales = per_token_quant_int8(x.reshape(rows * groups, width).contiguous())
        # A full 32K-token PCP8 prefill step supplies 4096 rows per rank.
        # Wider tiles reuse activations across more output channels on gfx938.
        if rows >= 512 and (groups, rank, width) == (8, 1024, 4096) and _supported_device(x.device.index):
            bm, bn, bk, warps = 128, 256, 64, 8
        elif width >= 256 and rank >= 64 and _supported_device(x.device.index):
            # Decode and its padded verification rows benefit from a longer
            # integer reduction tile. Grow the row tile with the workload so
            # weights are reused instead of reloaded for every 32-row block.
            # This changes scheduling only; quantization and scale order stay
            # identical, including masked row/channel/reduction tails.
            bm = min(128, max(16, triton.next_power_of_2(rows)))
            bn = 64 if bm <= 64 else 128
            processors = torch.cuda.get_device_properties(x.device).multi_processor_count
            while (bm > 16 and
                   groups * triton.cdiv(rows, bm) * triton.cdiv(rank, bn) < processors):
                bm //= 2
                if bm <= 64:
                    bn = 64
            bk = min(256, max(64, triton.next_power_of_2(width) // 16))
            if (bk == 64 or
                    groups * triton.cdiv(rows, bm) * triton.cdiv(rank, bn) < processors):
                # Few independent groups/channels cannot fill the device with
                # wide tiles. Short reductions also favor the smaller row tile.
                bm, bn, bk, warps = 32, 64, 64, 4
            else:
                warps = 4 if bm <= 64 else 8
        else:
            bm, bn, bk, warps = 32, 64, 64, 4
        _grouped_int8[(triton.cdiv(rows, bm), triton.cdiv(rank, bn), groups)](
            codes, weight, scales, scale, result, rows, width, groups, rank, width, bm, bn, bk,
            num_warps=warps)
    return result
