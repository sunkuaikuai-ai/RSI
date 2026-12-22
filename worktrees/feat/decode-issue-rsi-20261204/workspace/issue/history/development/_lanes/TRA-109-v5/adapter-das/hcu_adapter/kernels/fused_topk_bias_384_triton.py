# SPDX-License-Identifier: Apache-2.0
"""Single-wave register-level 384-expert Top-6 noaux_tc router kernel on gfx938.

Each token is handled by one wave64 (64 lanes x 6 experts/lane = 384 experts
exact), performing 6 unmasked coalesced wave64 loads with zero shared memory
and zero dead lanes. Supports both ``sigmoid`` (bypassing AITER's 8x32=256
expert cap) and ``sqrtsoftplus`` (DeepSeek-V4.1), optional per-expert
``e_score_correction_bias``, optional vision ``bias_vl`` sentinel selection,
optional padding row masking, renormalization, ``routed_scaling_factor``, and
``int32``/``int64`` expert indices with deterministic lowest-ID tie-breaking.

Also exposes ``fused_router_gemm_topk_384_k6`` combining Split-K BF16->FP32
router GEMM Stage 1 with fused partial reduction + single-wave Top-6 in two
total Triton launches.
"""
from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

from .router_stagger_triton import (
    project_splitk_partials,
    supported as router_gemm_supported,
)

_EXPERTS = 384
_TOPK = 6
_SCORING_MODES = {
    "sigmoid": 0,
    "sqrtsoftplus": 1,
}


@triton.jit
def _compute_expert_score(x, SCORING_MODE: tl.constexpr):
    if SCORING_MODE == 0:
        return tl.sigmoid(x)
    # Numerically stable softplus(x) = max(x, 0) + log1p(exp(-|x|)) using
    # Kahan's exact log1p identity (zero OCML calls, exact even at x = -35..+35).
    z = tl.exp(-tl.abs(x))
    u = 1.0 + z
    corr = tl.where(u == 1.0, z, (z * tl.log(u)) / (u - 1.0))
    return tl.sqrt(tl.maximum(x, 0.0) + corr)


@triton.jit
def _select_topk_64x6_store(
    s0,
    s1,
    s2,
    s3,
    s4,
    s5,
    c0,
    c1,
    c2,
    c3,
    c4,
    c5,
    l,
    row,
    is_padding_ptr,
    topk_weights_ptr,
    topk_ids_ptr,
    routed_scaling_factor,
    RENORM: tl.constexpr,
    HAS_PADDING: tl.constexpr,
):
    c0 = tl.where(c0 == c0, c0, -1e30)
    c1 = tl.where(c1 == c1, c1, -1e30)
    c2 = tl.where(c2 == c2, c2, -1e30)
    c3 = tl.where(c3 == c3, c3, -1e30)
    c4 = tl.where(c4 == c4, c4, -1e30)
    c5 = tl.where(c5 == c5, c5, -1e30)

    neg_inf = -float("inf")
    w_sum = 0.0
    sel_w = tl.zeros([64], dtype=tl.float32)
    sel_id = tl.zeros([64], dtype=tl.int32)

    for k in tl.static_range(6):
        lmax = tl.maximum(
            tl.maximum(tl.maximum(c0, c1), tl.maximum(c2, c3)),
            tl.maximum(c4, c5),
        )
        gmax = tl.max(lmax, axis=0)

        cand = tl.where(
            c0 == gmax,
            l,
            tl.where(
                c1 == gmax,
                l + 64,
                tl.where(
                    c2 == gmax,
                    l + 128,
                    tl.where(
                        c3 == gmax,
                        l + 192,
                        tl.where(
                            c4 == gmax,
                            l + 256,
                            tl.where(c5 == gmax, l + 320, 384),
                        ),
                    ),
                ),
            ),
        )
        eid = tl.min(cand, axis=0).to(tl.int32)

        win_v = tl.where(
            l == eid,
            s0,
            tl.where(
                l + 64 == eid,
                s1,
                tl.where(
                    l + 128 == eid,
                    s2,
                    tl.where(
                        l + 192 == eid,
                        s3,
                        tl.where(
                            l + 256 == eid,
                            s4,
                            tl.where(l + 320 == eid, s5, 0.0),
                        ),
                    ),
                ),
            ),
        )
        sw = tl.sum(win_v, axis=0)

        c0 = tl.where(l == eid, neg_inf, c0)
        c1 = tl.where(l + 64 == eid, neg_inf, c1)
        c2 = tl.where(l + 128 == eid, neg_inf, c2)
        c3 = tl.where(l + 192 == eid, neg_inf, c3)
        c4 = tl.where(l + 256 == eid, neg_inf, c4)
        c5 = tl.where(l + 320 == eid, neg_inf, c5)

        is_slot = l == k
        sel_w = tl.where(is_slot, sw, sel_w)
        sel_id = tl.where(is_slot, eid, sel_id)
        w_sum += sw

    if RENORM:
        sel_w = sel_w * (routed_scaling_factor / tl.where(w_sum > 0.0, w_sum, 1.0))
    else:
        sel_w = sel_w * routed_scaling_factor

    if HAS_PADDING:
        is_pad = tl.load(is_padding_ptr + row)
        sel_w = tl.where(is_pad, 0.0, sel_w)
        sel_id = tl.where(is_pad, -1, sel_id)

    om = l < 6
    out_off = row.to(tl.int64) * 6 + l
    tl.store(topk_weights_ptr + out_off, sel_w, mask=om)
    tl.store(topk_ids_ptr + out_off, sel_id, mask=om)


@triton.jit
def _topk_bias_384_k6_64x6_kernel(
    gating_output_ptr,
    correction_bias_ptr,
    is_padding_ptr,
    input_ids_ptr,
    bias_vl_ptr,
    image_sentinel_lo,
    topk_weights_ptr,
    topk_ids_ptr,
    routed_scaling_factor,
    SCORING_MODE: tl.constexpr,
    RENORM: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_PADDING: tl.constexpr,
    HAS_VL: tl.constexpr,
):
    row = tl.program_id(0)
    l = tl.arange(0, 64)
    base = gating_output_ptr + row.to(tl.int64) * 384

    s0 = _compute_expert_score(tl.load(base + l).to(tl.float32), SCORING_MODE)
    s1 = _compute_expert_score(tl.load(base + l + 64).to(tl.float32), SCORING_MODE)
    s2 = _compute_expert_score(tl.load(base + l + 128).to(tl.float32), SCORING_MODE)
    s3 = _compute_expert_score(tl.load(base + l + 192).to(tl.float32), SCORING_MODE)
    s4 = _compute_expert_score(tl.load(base + l + 256).to(tl.float32), SCORING_MODE)
    s5 = _compute_expert_score(tl.load(base + l + 320).to(tl.float32), SCORING_MODE)

    if HAS_BIAS:
        b0 = tl.load(correction_bias_ptr + l).to(tl.float32)
        b1 = tl.load(correction_bias_ptr + l + 64).to(tl.float32)
        b2 = tl.load(correction_bias_ptr + l + 128).to(tl.float32)
        b3 = tl.load(correction_bias_ptr + l + 192).to(tl.float32)
        b4 = tl.load(correction_bias_ptr + l + 256).to(tl.float32)
        b5 = tl.load(correction_bias_ptr + l + 320).to(tl.float32)
    else:
        b0 = tl.zeros([64], dtype=tl.float32)
        b1 = b0
        b2 = b0
        b3 = b0
        b4 = b0
        b5 = b0

    if HAS_VL:
        tok = tl.load(input_ids_ptr + row).to(tl.int64)
        is_img = (tok >= image_sentinel_lo) & (tok < image_sentinel_lo + 5)
        b0 = tl.where(is_img, tl.load(bias_vl_ptr + l).to(tl.float32), b0)
        b1 = tl.where(is_img, tl.load(bias_vl_ptr + l + 64).to(tl.float32), b1)
        b2 = tl.where(is_img, tl.load(bias_vl_ptr + l + 128).to(tl.float32), b2)
        b3 = tl.where(is_img, tl.load(bias_vl_ptr + l + 192).to(tl.float32), b3)
        b4 = tl.where(is_img, tl.load(bias_vl_ptr + l + 256).to(tl.float32), b4)
        b5 = tl.where(is_img, tl.load(bias_vl_ptr + l + 320).to(tl.float32), b5)

    _select_topk_64x6_store(
        s0,
        s1,
        s2,
        s3,
        s4,
        s5,
        s0 + b0,
        s1 + b1,
        s2 + b2,
        s3 + b3,
        s4 + b4,
        s5 + b5,
        l,
        row,
        is_padding_ptr,
        topk_weights_ptr,
        topk_ids_ptr,
        routed_scaling_factor,
        RENORM=RENORM,
        HAS_PADDING=HAS_PADDING,
    )


@triton.jit
def _fused_splitk_reduce_topk_384_k6_64x6_kernel(
    partials_ptr,
    correction_bias_ptr,
    is_padding_ptr,
    input_ids_ptr,
    bias_vl_ptr,
    image_sentinel_lo,
    topk_weights_ptr,
    topk_ids_ptr,
    M,
    routed_scaling_factor,
    SPLIT_K: tl.constexpr,
    SCORING_MODE: tl.constexpr,
    RENORM: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_PADDING: tl.constexpr,
    HAS_VL: tl.constexpr,
):
    row = tl.program_id(0)
    l = tl.arange(0, 64)
    stride_sk = M * 384
    base = row.to(tl.int64) * 384 + l

    lg0 = tl.load(partials_ptr + base).to(tl.float32)
    lg1 = tl.load(partials_ptr + base + 64).to(tl.float32)
    lg2 = tl.load(partials_ptr + base + 128).to(tl.float32)
    lg3 = tl.load(partials_ptr + base + 192).to(tl.float32)
    lg4 = tl.load(partials_ptr + base + 256).to(tl.float32)
    lg5 = tl.load(partials_ptr + base + 320).to(tl.float32)
    for sk in tl.static_range(1, SPLIT_K):
        p = partials_ptr + sk * stride_sk + base
        lg0 += tl.load(p).to(tl.float32)
        lg1 += tl.load(p + 64).to(tl.float32)
        lg2 += tl.load(p + 128).to(tl.float32)
        lg3 += tl.load(p + 192).to(tl.float32)
        lg4 += tl.load(p + 256).to(tl.float32)
        lg5 += tl.load(p + 320).to(tl.float32)

    s0 = _compute_expert_score(lg0, SCORING_MODE)
    s1 = _compute_expert_score(lg1, SCORING_MODE)
    s2 = _compute_expert_score(lg2, SCORING_MODE)
    s3 = _compute_expert_score(lg3, SCORING_MODE)
    s4 = _compute_expert_score(lg4, SCORING_MODE)
    s5 = _compute_expert_score(lg5, SCORING_MODE)

    if HAS_BIAS:
        b0 = tl.load(correction_bias_ptr + l).to(tl.float32)
        b1 = tl.load(correction_bias_ptr + l + 64).to(tl.float32)
        b2 = tl.load(correction_bias_ptr + l + 128).to(tl.float32)
        b3 = tl.load(correction_bias_ptr + l + 192).to(tl.float32)
        b4 = tl.load(correction_bias_ptr + l + 256).to(tl.float32)
        b5 = tl.load(correction_bias_ptr + l + 320).to(tl.float32)
    else:
        b0 = tl.zeros([64], dtype=tl.float32)
        b1 = b0
        b2 = b0
        b3 = b0
        b4 = b0
        b5 = b0

    if HAS_VL:
        tok = tl.load(input_ids_ptr + row).to(tl.int64)
        is_img = (tok >= image_sentinel_lo) & (tok < image_sentinel_lo + 5)
        b0 = tl.where(is_img, tl.load(bias_vl_ptr + l).to(tl.float32), b0)
        b1 = tl.where(is_img, tl.load(bias_vl_ptr + l + 64).to(tl.float32), b1)
        b2 = tl.where(is_img, tl.load(bias_vl_ptr + l + 128).to(tl.float32), b2)
        b3 = tl.where(is_img, tl.load(bias_vl_ptr + l + 192).to(tl.float32), b3)
        b4 = tl.where(is_img, tl.load(bias_vl_ptr + l + 256).to(tl.float32), b4)
        b5 = tl.where(is_img, tl.load(bias_vl_ptr + l + 320).to(tl.float32), b5)

    _select_topk_64x6_store(
        s0,
        s1,
        s2,
        s3,
        s4,
        s5,
        s0 + b0,
        s1 + b1,
        s2 + b2,
        s3 + b3,
        s4 + b4,
        s5 + b5,
        l,
        row,
        is_padding_ptr,
        topk_weights_ptr,
        topk_ids_ptr,
        routed_scaling_factor,
        RENORM=RENORM,
        HAS_PADDING=HAS_PADDING,
    )


def _is_gfx938(device: torch.device) -> bool:
    return (
        torch.version.hip is not None
        and device.type == "cuda"
        and torch.cuda.get_device_properties(device).gcnArchName.split(":")[0]
        == "gfx938"
    )


def _validate_optional_routing_tensors(
    dev: torch.device,
    num_tokens: int,
    e_score_correction_bias: torch.Tensor | None,
    is_padding: torch.Tensor | None,
    input_ids: torch.Tensor | None,
    bias_vl: torch.Tensor | None,
    image_sentinel_lo: int,
) -> bool:
    if e_score_correction_bias is not None:
        if (
            not isinstance(e_score_correction_bias, torch.Tensor)
            or e_score_correction_bias.device != dev
            or e_score_correction_bias.dtype
            not in (torch.float32, torch.bfloat16, torch.float16)
            or tuple(e_score_correction_bias.shape) != (_EXPERTS,)
            or not e_score_correction_bias.is_contiguous()
        ):
            return False
    if is_padding is not None:
        if (
            not isinstance(is_padding, torch.Tensor)
            or is_padding.device != dev
            or is_padding.dtype != torch.bool
            or is_padding.ndim != 1
            or is_padding.shape[0] < num_tokens
            or not is_padding.is_contiguous()
        ):
            return False
    if bias_vl is not None and image_sentinel_lo > 0:
        if (
            not isinstance(bias_vl, torch.Tensor)
            or bias_vl.device != dev
            or bias_vl.dtype not in (torch.float32, torch.bfloat16, torch.float16)
            or tuple(bias_vl.shape) != (_EXPERTS,)
            or not bias_vl.is_contiguous()
            or not isinstance(input_ids, torch.Tensor)
            or input_ids.device != dev
            or input_ids.ndim != 1
            or input_ids.shape[0] < num_tokens
            or input_ids.dtype not in (torch.int32, torch.int64)
            or not input_ids.is_contiguous()
        ):
            return False
    return True


def supported_topk_384_k6(
    gating_output: torch.Tensor,
    e_score_correction_bias: torch.Tensor | None = None,
    *,
    scoring_func: str = "sigmoid",
    topk: int = _TOPK,
    renormalize: bool = True,
    routed_scaling_factor: float = 1.0,
    indices_dtype: torch.dtype | None = torch.int32,
    is_padding: torch.Tensor | None = None,
    input_ids: torch.Tensor | None = None,
    bias_vl: torch.Tensor | None = None,
    image_sentinel_lo: int = 0,
) -> bool:
    del renormalize
    if (
        not isinstance(gating_output, torch.Tensor)
        or torch.is_grad_enabled()
        or gating_output.ndim != 2
        or gating_output.shape[1] != _EXPERTS
        or gating_output.dtype not in (torch.float32, torch.bfloat16, torch.float16)
        or not gating_output.is_contiguous()
        or scoring_func not in _SCORING_MODES
        or topk != _TOPK
        or not (
            isinstance(routed_scaling_factor, (int, float))
            and math.isfinite(float(routed_scaling_factor))
        )
        or (indices_dtype is not None and indices_dtype not in (torch.int32, torch.int64))
        or not _is_gfx938(gating_output.device)
    ):
        return False
    return _validate_optional_routing_tensors(
        gating_output.device,
        gating_output.shape[0],
        e_score_correction_bias,
        is_padding,
        input_ids,
        bias_vl,
        image_sentinel_lo,
    )


def fused_topk_bias_384_k6(
    gating_output: torch.Tensor,
    e_score_correction_bias: torch.Tensor | None = None,
    *,
    scoring_func: str = "sigmoid",
    topk: int = _TOPK,
    renormalize: bool = True,
    routed_scaling_factor: float = 1.0,
    indices_dtype: torch.dtype | None = torch.int32,
    is_padding: torch.Tensor | None = None,
    input_ids: torch.Tensor | None = None,
    bias_vl: torch.Tensor | None = None,
    image_sentinel_lo: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not supported_topk_384_k6(
        gating_output,
        e_score_correction_bias,
        scoring_func=scoring_func,
        topk=topk,
        renormalize=renormalize,
        routed_scaling_factor=routed_scaling_factor,
        indices_dtype=indices_dtype,
        is_padding=is_padding,
        input_ids=input_ids,
        bias_vl=bias_vl,
        image_sentinel_lo=image_sentinel_lo,
    ):
        raise ValueError("Unqualified 384-expert Top-6 routing contract")

    out_idx_dtype = torch.int32 if indices_dtype is None else indices_dtype
    num_tokens = gating_output.shape[0]
    topk_weights = torch.empty(
        (num_tokens, _TOPK), dtype=torch.float32, device=gating_output.device
    )
    topk_ids = torch.empty(
        (num_tokens, _TOPK), dtype=out_idx_dtype, device=gating_output.device
    )
    if num_tokens == 0:
        return topk_weights, topk_ids

    has_vl = bias_vl is not None and image_sentinel_lo > 0
    _topk_bias_384_k6_64x6_kernel[(num_tokens,)](
        gating_output,
        e_score_correction_bias,
        is_padding,
        input_ids,
        bias_vl,
        int(image_sentinel_lo),
        topk_weights,
        topk_ids,
        float(routed_scaling_factor),
        SCORING_MODE=_SCORING_MODES[scoring_func],
        RENORM=bool(renormalize),
        HAS_BIAS=e_score_correction_bias is not None,
        HAS_PADDING=is_padding is not None,
        HAS_VL=has_vl,
        num_warps=1,
    )
    return topk_weights, topk_ids


def fused_router_gemm_topk_384_k6(
    hidden_states: torch.Tensor,
    router_weight: torch.Tensor,
    e_score_correction_bias: torch.Tensor | None = None,
    *,
    scoring_func: str = "sigmoid",
    topk: int = _TOPK,
    renormalize: bool = True,
    routed_scaling_factor: float = 1.0,
    indices_dtype: torch.dtype | None = torch.int32,
    is_padding: torch.Tensor | None = None,
    input_ids: torch.Tensor | None = None,
    bias_vl: torch.Tensor | None = None,
    image_sentinel_lo: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused BF16->FP32 Split-K Router GEMM + single-wave 64x6 Top-6 routing."""
    if not router_gemm_supported(hidden_states, router_weight):
        raise ValueError("Unqualified BF16->FP32 fused router GEMM contract")
    if (
        scoring_func not in _SCORING_MODES
        or topk != _TOPK
        or not (
            isinstance(routed_scaling_factor, (int, float))
            and math.isfinite(float(routed_scaling_factor))
        )
        or (indices_dtype is not None and indices_dtype not in (torch.int32, torch.int64))
        or not _validate_optional_routing_tensors(
            hidden_states.device,
            hidden_states.shape[0],
            e_score_correction_bias,
            is_padding,
            input_ids,
            bias_vl,
            image_sentinel_lo,
        )
    ):
        raise ValueError("Unqualified 384-expert Top-6 routing contract")

    out_idx_dtype = torch.int32 if indices_dtype is None else indices_dtype
    num_tokens = hidden_states.shape[0]
    topk_weights = torch.empty(
        (num_tokens, _TOPK), dtype=torch.float32, device=hidden_states.device
    )
    topk_ids = torch.empty(
        (num_tokens, _TOPK), dtype=out_idx_dtype, device=hidden_states.device
    )
    if num_tokens == 0:
        return topk_weights, topk_ids

    partials, split_k = project_splitk_partials(hidden_states, router_weight)
    has_vl = bias_vl is not None and image_sentinel_lo > 0
    _fused_splitk_reduce_topk_384_k6_64x6_kernel[(num_tokens,)](
        partials,
        e_score_correction_bias,
        is_padding,
        input_ids,
        bias_vl,
        int(image_sentinel_lo),
        topk_weights,
        topk_ids,
        num_tokens,
        float(routed_scaling_factor),
        SPLIT_K=split_k,
        SCORING_MODE=_SCORING_MODES[scoring_func],
        RENORM=bool(renormalize),
        HAS_BIAS=e_score_correction_bias is not None,
        HAS_PADDING=is_padding is not None,
        HAS_VL=has_vl,
        num_warps=1,
    )
    return topk_weights, topk_ids


__all__ = [
    "fused_router_gemm_topk_384_k6",
    "fused_topk_bias_384_k6",
    "supported_topk_384_k6",
]
