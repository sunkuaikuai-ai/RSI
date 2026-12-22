# SPDX-License-Identifier: Apache-2.0
"""Grouped channel-INT8 output projection for gfx938."""
from functools import lru_cache
import logging
import os

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from .indexer_topk_post_triton import _supported_device


@triton.jit
def _fast_in_quant_int8(x_ptr, xq_ptr, scale_ptr, N: tl.constexpr, BLOCK: tl.constexpr):
    row_id = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    x = tl.load(x_ptr + row_id.to(tl.int64) * N + cols).to(tl.float32)
    absmax = tl.maximum(tl.max(tl.abs(x)), 1e-10)
    scale_x = absmax / 127
    x_q = x * (127 / absmax)
    x_q = libdevice.nearbyint(x_q).to(tl.int8)
    tl.store(xq_ptr + row_id.to(tl.int64) * N + cols, x_q)
    tl.store(scale_ptr + row_id, scale_x)


@triton.jit
def _grouped_int8_decode_sk1(
    codes, weight, row_scale, channel_scale, out, rows,
    groups: tl.constexpr, rank: tl.constexpr, width: tl.constexpr,
    bm: tl.constexpr, bn: tl.constexpr, bk: tl.constexpr,
):
    m = tl.program_id(0) * bm + tl.arange(0, bm)
    n = tl.program_id(1) * bn + tl.arange(0, bn)
    group = tl.program_id(2)
    k = tl.arange(0, bk)
    mask_m = m < rows
    a = codes + (m[:, None].to(tl.int64) * groups + group) * width + k[None, :].to(tl.int64)
    b = weight + (group * rank + n[None, :].to(tl.int64)) * width + k[:, None].to(tl.int64)
    acc = tl.zeros((bm, bn), dtype=tl.int32)
    for _ in range(width // bk):
        av = tl.load(a, mask=mask_m[:, None], other=0)
        bv = tl.load(b)
        acc = tl.dot(av, bv, acc, out_dtype=tl.int32)
        a += bk
        b += bk
    xs = tl.load(row_scale + m * groups + group, mask=mask_m, other=0.0).to(tl.float32)
    ws = tl.load(channel_scale + group * rank + n).to(tl.float32)
    v = (acc.to(tl.float32) * xs[:, None] * ws[None, :]).to(tl.bfloat16)
    tl.store(
        out + (m[:, None].to(tl.int64) * groups + group) * rank + n[None, :].to(tl.int64),
        v, mask=mask_m[:, None],
    )


@triton.jit
def _grouped_int8_splitk_s1(
    codes, weight, partial, rows,
    groups: tl.constexpr, rank: tl.constexpr, width: tl.constexpr,
    bm: tl.constexpr, bn: tl.constexpr, bk: tl.constexpr, split_k: tl.constexpr,
):
    pid_mn = tl.program_id(0)
    group = tl.program_id(1)
    pid_k = tl.program_id(2)
    num_n = rank // bn
    pid_m = pid_mn // num_n
    pid_n = pid_mn % num_n

    k_tiles = width // bk
    t_start = (pid_k * k_tiles) // split_k
    t_end = ((pid_k + 1) * k_tiles) // split_k

    m = pid_m * bm + tl.arange(0, bm)
    n = pid_n * bn + tl.arange(0, bn)
    k = tl.arange(0, bk)
    mask_m = m < rows

    base_k = t_start * bk
    a = codes + (m[:, None].to(tl.int64) * groups + group) * width + (base_k + k[None, :]).to(tl.int64)
    b = weight + (group * rank + n[None, :].to(tl.int64)) * width + (base_k + k[:, None]).to(tl.int64)
    acc = tl.zeros((bm, bn), dtype=tl.int32)
    for _ in range(t_start, t_end):
        av = tl.load(a, mask=mask_m[:, None], other=0)
        bv = tl.load(b)
        acc = tl.dot(av, bv, acc, out_dtype=tl.int32)
        a += bk
        b += bk

    out_cols = groups * rank
    p_base = pid_k.to(tl.int64) * rows * out_cols
    p_ptrs = partial + p_base + (m[:, None].to(tl.int64) * groups + group) * rank + n[None, :].to(tl.int64)
    tl.store(p_ptrs, acc, mask=mask_m[:, None])


@triton.jit
def _grouped_int8_splitk_s2_bf16(
    partial, row_scale, channel_scale, out, rows,
    groups: tl.constexpr, rank: tl.constexpr, split_k: tl.constexpr, block_n: tl.constexpr,
):
    row = tl.program_id(0)
    pid_n = tl.program_id(1)
    group = tl.program_id(2)
    n = pid_n * block_n + tl.arange(0, block_n)
    out_cols = groups * rank
    stride_s = tl.full((), 1, tl.int64) * rows * out_cols
    base = (row.to(tl.int64) * groups + group) * rank + n.to(tl.int64)
    acc = tl.zeros((block_n,), dtype=tl.int32)
    for s in tl.static_range(split_k):
        acc += tl.load(partial + s * stride_s + base)
    xs = tl.load(row_scale + row * groups + group).to(tl.float32)
    ws = tl.load(channel_scale + group * rank + n).to(tl.float32)
    v = (acc.to(tl.float32) * xs * ws).to(tl.bfloat16)
    tl.store(out + base, v)


@triton.jit
def _grouped_int8_splitk_s2_quant(
    partial, row_scale, channel_scale, z_q, z_s, rows,
    groups: tl.constexpr, rank: tl.constexpr, split_k: tl.constexpr,
):
    row = tl.program_id(0)
    OUT_COLS: tl.constexpr = groups * rank
    cols = tl.arange(0, OUT_COLS)
    grp = cols // rank

    stride_s = tl.full((), 1, tl.int64) * rows * OUT_COLS
    base = row.to(tl.int64) * OUT_COLS + cols.to(tl.int64)
    acc = tl.zeros((OUT_COLS,), dtype=tl.int32)
    for s in tl.static_range(split_k):
        acc += tl.load(partial + s * stride_s + base)
    xs = tl.load(row_scale + row * groups + grp).to(tl.float32)
    ws = tl.load(channel_scale + cols).to(tl.float32)
    # Match unfused BF16 WO-A output followed by symmetric dynamic per-token INT8 quant.
    v = (acc.to(tl.float32) * xs * ws).to(tl.bfloat16).to(tl.float32)
    absmax = tl.max(tl.abs(v), axis=0)
    scale = absmax / 127.0
    inv = tl.where(absmax == 0.0, 0.0, 127.0 / absmax)
    q = libdevice.nearbyint(v * inv)
    q = tl.minimum(tl.maximum(q, -128.0), 127.0).to(tl.int8)
    tl.store(z_q + base, q)
    tl.store(z_s + row, scale)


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


def try_grouped_projection(x, weight, scale):
    if (not x.is_cuda or x.ndim != 3 or x.shape[1:] != (8, 4096)
            or not 128 <= x.shape[0] <= 16384 or not x.is_contiguous()
            or x.dtype != torch.bfloat16 or weight.shape != (8192, 4096)
            or weight.dtype != torch.int8 or not weight.is_contiguous()
            or scale.shape != (8192, 1) or scale.dtype != torch.float32 or not scale.is_contiguous()
            or x.device != weight.device or x.device != scale.device
            or not _supported_device(x.device.index)):
        return None
    quantize = _quantizer()
    if quantize is None:
        return None
    rows = x.shape[0]
    # The 64-byte pad breaks the 32 KiB row stride on full prefill batches.
    pitch = 4160 if rows >= 2048 else 4096
    codes = torch.empty((rows * 8, pitch), dtype=torch.int8, device=x.device)
    scales = torch.empty(rows * 8, dtype=torch.float32, device=x.device)
    quantize[(rows * 8,)](x, codes, scales, 4096, pitch, 4096, 4096,
                          num_warps=8, num_stages=1)
    out = x.new_empty((rows, 8, 1024))
    # For exactly one 128-row block, a narrower output tile increases
    # parallelism and the longer reduction tile reduces loop iterations.
    bn, bk = (128, 128) if rows == 128 else (256, 64)
    _grouped_int8[(triton.cdiv(rows, 128), triton.cdiv(1024, bn), 8)](
        codes, weight, scales, scale, out, rows, pitch, 8, 1024, 4096, 128, bn, bk,
        num_warps=8, matrix_instr_nonkdim=16)
    return out


def _decode_wo_a_eligible(x, weight, scale):
    return (
        x.is_cuda
        and x.ndim == 3
        and x.shape[1:] == (8, 4096)
        and 1 <= x.shape[0] <= 48
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and weight.shape == (8192, 4096)
        and weight.dtype == torch.int8
        and weight.is_contiguous()
        and scale.shape in ((8192, 1), (8192,))
        and scale.dtype == torch.float32
        and scale.is_contiguous()
        and x.device == weight.device == scale.device
        and _supported_device(x.device.index)
    )


@triton.jit
def _quant_group_major_int8(
    x_ptr,
    codes_ptr,
    scales_ptr,
    rows,
    GROUPS: tl.constexpr,
    WIDTH: tl.constexpr,
):
    i64 = tl.full((), 1, tl.int64)
    pid = tl.program_id(0) * i64
    rows_i64 = rows * i64
    g = pid % GROUPS
    m = pid // GROUPS
    offs = tl.arange(0, WIDTH)
    x = tl.load(x_ptr + pid * WIDTH + offs).to(tl.float32)
    absmax = tl.maximum(tl.max(tl.abs(x), axis=0), 1e-10)
    scale_x = absmax / 127.0
    x_q = libdevice.nearbyint(x * (127.0 / absmax)).to(tl.int8)
    dst_row = g * rows_i64 + m
    tl.store(scales_ptr + dst_row, scale_x)
    tl.store(codes_ptr + dst_row * WIDTH + offs, x_q)


@triton.jit
def _interleave_quant_8_groups_int8(
    y0_ptr,
    y1_ptr,
    y2_ptr,
    y3_ptr,
    y4_ptr,
    y5_ptr,
    y6_ptr,
    y7_ptr,
    q_ptr,
    s_ptr,
    RANK: tl.constexpr,
):
    i64 = tl.full((), 1, tl.int64)
    m = tl.program_id(0) * i64
    offs = tl.arange(0, RANK)
    src_off = m * RANK + offs
    v0 = tl.load(y0_ptr + src_off).to(tl.float32)
    v1 = tl.load(y1_ptr + src_off).to(tl.float32)
    v2 = tl.load(y2_ptr + src_off).to(tl.float32)
    v3 = tl.load(y3_ptr + src_off).to(tl.float32)
    v4 = tl.load(y4_ptr + src_off).to(tl.float32)
    v5 = tl.load(y5_ptr + src_off).to(tl.float32)
    v6 = tl.load(y6_ptr + src_off).to(tl.float32)
    v7 = tl.load(y7_ptr + src_off).to(tl.float32)
    m01 = tl.maximum(tl.abs(v0), tl.abs(v1))
    m23 = tl.maximum(tl.abs(v2), tl.abs(v3))
    m45 = tl.maximum(tl.abs(v4), tl.abs(v5))
    m67 = tl.maximum(tl.abs(v6), tl.abs(v7))
    row_absmax = tl.max(tl.maximum(tl.maximum(m01, m23), tl.maximum(m45, m67)), axis=0)
    scale = row_absmax / 127.0
    inv = tl.where(row_absmax == 0.0, 0.0, 127.0 / row_absmax)
    dst_base = m * (8 * RANK) + offs
    tl.store(s_ptr + m, scale)
    tl.store(q_ptr + dst_base + 0 * RANK, tl.clamp(libdevice.nearbyint(v0 * inv), -128.0, 127.0).to(tl.int8))
    tl.store(q_ptr + dst_base + 1 * RANK, tl.clamp(libdevice.nearbyint(v1 * inv), -128.0, 127.0).to(tl.int8))
    tl.store(q_ptr + dst_base + 2 * RANK, tl.clamp(libdevice.nearbyint(v2 * inv), -128.0, 127.0).to(tl.int8))
    tl.store(q_ptr + dst_base + 3 * RANK, tl.clamp(libdevice.nearbyint(v3 * inv), -128.0, 127.0).to(tl.int8))
    tl.store(q_ptr + dst_base + 4 * RANK, tl.clamp(libdevice.nearbyint(v4 * inv), -128.0, 127.0).to(tl.int8))
    tl.store(q_ptr + dst_base + 5 * RANK, tl.clamp(libdevice.nearbyint(v5 * inv), -128.0, 127.0).to(tl.int8))
    tl.store(q_ptr + dst_base + 6 * RANK, tl.clamp(libdevice.nearbyint(v6 * inv), -128.0, 127.0).to(tl.int8))
    tl.store(q_ptr + dst_base + 7 * RANK, tl.clamp(libdevice.nearbyint(v7 * inv), -128.0, 127.0).to(tl.int8))


def _batched_prefill_quantized(x, weight, scale):
    """Use the packaged HIP NT GEMM on token-major groups in eager prefill."""
    if torch.compiler.is_compiling() or not torch.version.hip:
        return None
    rows = x.shape[0]
    if rows > 32768 or x.is_neg() or weight.is_neg() or scale.is_neg():
        return None
    with torch.cuda.device(x.device):
        # The provider lazily loads an extension and builds per-thread plans.
        if torch.cuda.is_current_stream_capturing():
            return None
        try:
            from .dsv41_int8_cpp import _native_ops
        except ImportError:
            return None
        ops = _native_ops()
        if ops is None:
            return None
        _, gemm_out, _ = ops
        # The packaged quantizer uses roundf. Preserve the model's nearbyint
        # convention and reuse the existing WO-B epilogue with one partial.
        codes = torch.empty((rows, 8, 4096), dtype=torch.int8, device=x.device)
        scales = torch.empty((rows, 8), dtype=torch.float32, device=x.device)
        acc = torch.empty((rows, 8, 1024), dtype=torch.int32, device=x.device)
        _fast_in_quant_int8[(rows * 8,)](x, codes, scales, 4096, 4096, num_warps=4, num_stages=1)
        gemm_out(codes, weight, acc, 8, 0, False, 0)
        del codes
        z_q = torch.empty((rows, 8192), dtype=torch.int8, device=x.device)
        z_s = torch.empty((rows, 1), dtype=torch.float32, device=x.device)
        _grouped_int8_splitk_s2_quant[(rows,)](
            acc, scales, scale, z_q, z_s, rows, 8, 1024, 1, num_warps=8, num_stages=1,
        )
        return z_q, z_s


def _prefill_scheme_a_quantized(x, weight, scale):
    if (
        not x.is_cuda
        or x.ndim != 3
        or x.shape[0] <= 0
        or x.shape[1:] != (8, 4096)
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or weight.shape != (8192, 4096)
        or weight.dtype != torch.int8
        or not weight.is_contiguous()
        or scale.shape not in ((8192, 1), (8192,))
        or scale.dtype != torch.float32
        or not scale.is_contiguous()
        or not (x.device == weight.device == scale.device)
        or not _supported_device(x.device.index)
    ):
        return None
    batched = _batched_prefill_quantized(x, weight, scale)
    if batched is not None:
        return batched
    try:
        from hcu_adapter.kernels.int8_scaled_mm_cpp import try_scaled_mm
    except ImportError:
        return None
    if not callable(try_scaled_mm):
        return None
    rows = x.shape[0]
    codes = torch.empty((8, rows, 4096), dtype=torch.int8, device=x.device)
    scales = torch.empty((8, rows), dtype=torch.float32, device=x.device)
    _quant_group_major_int8[(rows * 8,)](
        x, codes, scales, rows, 8, 4096,
        num_warps=4, num_stages=1,
    )
    outs = []
    for g in range(8):
        y_g = try_scaled_mm(
            codes[g],
            weight[g * 1024:(g + 1) * 1024],
            scales[g],
            scale[g * 1024:(g + 1) * 1024],
        )
        if y_g is None:
            return None
        outs.append(y_g)
    z_q = torch.empty((rows, 8192), dtype=torch.int8, device=x.device)
    z_s = torch.empty((rows, 1), dtype=torch.float32, device=x.device)
    _interleave_quant_8_groups_int8[(rows,)](
        outs[0], outs[1], outs[2], outs[3], outs[4], outs[5], outs[6], outs[7],
        z_q, z_s, 1024,
        num_warps=4, num_stages=1,
    )
    return z_q, z_s


@lru_cache(maxsize=16)
def _prefill_min_rows(raw):
    """Cache by setting so a changed threshold takes effect on the next prefill."""
    if raw is None or raw == "":
        return 2048
    value = raw.strip().lower()
    if value in ("off", "false"):
        return 0
    # Bound the conversion before int() and respect try_scaled_mm's int32 M.
    if len(value) <= 10 and value.isascii() and value.isdecimal():
        rows = int(value)
        if rows <= 2147483647:
            return rows
    logging.getLogger(__name__).warning(
        "Invalid HCU_DSV41_WOA_PREFILL_MIN_ROWS=%.64r, using 2048", raw
    )
    return 2048


def grouped_projection_quantized(x, weight, scale):
    """Fused WO-A grouped INT8 projection + per-token dynamic INT8 output quant.

    Return WO-B codes [M, 8192] and FP32 scales [M, 1], or None for the
    original WO-A and WO-B path. A zero prefill threshold disables Scheme-A.
    """
    if _decode_wo_a_eligible(x, weight, scale):
        rows = x.shape[0]
        bm = 16 if rows <= 16 else 32 if rows <= 32 else 64
        codes = torch.empty((rows * 8, 4096), dtype=torch.int8, device=x.device)
        scales = torch.empty((rows * 8,), dtype=torch.float32, device=x.device)
        _fast_in_quant_int8[(rows * 8,)](x, codes, scales, 4096, 4096, num_warps=4, num_stages=1)
        split_k, bn, bk = 2, 128, 256
        partial = torch.empty((split_k, rows, 8192), dtype=torch.int32, device=x.device)
        _grouped_int8_splitk_s1[(triton.cdiv(rows, bm) * (1024 // bn), 8, split_k)](
            codes, weight, partial, rows, 8, 1024, 4096, bm, bn, bk, split_k,
            num_warps=4, num_stages=1, matrix_instr_nonkdim=16,
        )
        z_q = torch.empty((rows, 8192), dtype=torch.int8, device=x.device)
        z_s = torch.empty((rows, 1), dtype=torch.float32, device=x.device)
        _grouped_int8_splitk_s2_quant[(rows,)](
            partial, scales, scale, z_q, z_s, rows, 8, 1024, split_k,
            num_warps=8, num_stages=1,
        )
        return z_q, z_s
    if x.ndim != 3 or x.shape[0] <= 48:
        return None
    min_rows = _prefill_min_rows(os.environ.get("HCU_DSV41_WOA_PREFILL_MIN_ROWS"))
    if min_rows and x.shape[0] >= min_rows:
        return _prefill_scheme_a_quantized(x, weight, scale)
    return None


def grouped_projection(x, weight, scale):
    from lightop.quant import per_token_quant_int8

    rows, groups, width = x.shape
    rank = weight.shape[0] // groups
    if _decode_wo_a_eligible(x, weight, scale):
        bm = 16 if rows <= 16 else 32 if rows <= 32 else 64
        codes = torch.empty((rows * 8, 4096), dtype=torch.int8, device=x.device)
        scales = torch.empty((rows * 8,), dtype=torch.float32, device=x.device)
        _fast_in_quant_int8[(rows * 8,)](x, codes, scales, 4096, 4096, num_warps=4, num_stages=1)
        result = x.new_empty((rows, 8, 1024))
        if rows <= 16:
            split_k, bn, bk = 2, 128, 256
            partial = torch.empty((split_k, rows, 8192), dtype=torch.int32, device=x.device)
            _grouped_int8_splitk_s1[(triton.cdiv(rows, bm) * (1024 // bn), 8, split_k)](
                codes, weight, partial, rows, 8, 1024, 4096, bm, bn, bk, split_k,
                num_warps=4, num_stages=1, matrix_instr_nonkdim=16,
            )
            _grouped_int8_splitk_s2_bf16[(rows, 1024 // 256, 8)](
                partial, scales, scale, result, rows, 8, 1024, split_k, 256,
                num_warps=4, num_stages=1,
            )
        else:
            _grouped_int8_decode_sk1[(triton.cdiv(rows, bm), 1024 // 64, 8)](
                codes, weight, scales, scale, result, rows, 8, 1024, 4096, bm, 64, 256,
                num_warps=4, num_stages=2, matrix_instr_nonkdim=16,
            )
        return result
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
