# SPDX-License-Identifier: Apache-2.0
"""DSV4.1 gfx938 Decode boundary backed by LightOp's BF16x3 projection."""

from dataclasses import dataclass
from functools import lru_cache
from importlib import import_module
from inspect import signature
import logging

import torch
import triton
import triton.language as tl

from .mhc_boundary_triton import supported as boundary_supported

LOG = logging.getLogger('hcu.adapter')
MAX_ROWS = 252
_FP32_MAX = torch.finfo(torch.float32).max


@dataclass(frozen=True)
class PreparedWeight:
    weight: torch.Tensor
    version: int | None
    parts: tuple[torch.Tensor, ...]
    swa_prefix: str


# Kept alive for the lifetime of the graphs that reference the packed weights.
_weights: dict[int, PreparedWeight] = {}
_enabled = False


def enabled():
    """Dispatch policy that an RSIPod transaction can swap after preparation."""
    return _enabled


@lru_cache(maxsize=1)
def load_provider():
    api = import_module('lightop.hc_mix_stats')
    stats = api.hc_mix_stats_sinkhorn_bf16x3
    split = api.split_bf16_hc_weight
    stats_signature = signature(stats)
    if tuple(stats_signature.parameters) != (
        'x', 'weight_parts', 'scale', 'base', 'sinkhorn_iters', 'rms_eps', 'hc_eps', 'hc_mult'
    ):
        raise TypeError('LightOp Python BF16x3 signature changed')
    stats_signature.bind(*([None] * 8))
    signature(split).bind(None)
    if not callable(api.op.hc_mix_stats_sinkhorn_bf16x3):
        raise TypeError('LightOp native BF16x3 entry is unavailable')
    return stats, split


def _version(weight):
    return None if weight.is_inference() else weight._version


def prepare_weight(weight, swa_prefix, split):
    """Build and validate the projection once, on the model-load stream."""
    if (weight.shape != (24, 20480) or weight.dtype != torch.float32
            or not weight.is_cuda or not weight.is_contiguous()
            or weight.is_neg() or weight.is_conj()):
        return None
    parts = tuple(split(weight))
    if len(parts) != 3 or any(
        part.shape != weight.shape or part.dtype != torch.bfloat16
        or part.device != weight.device or not part.is_contiguous()
        or part.is_neg() or part.is_conj() or part.data_ptr() % 16
        for part in parts
    ):
        raise ValueError('LightOp returned invalid BF16x3 projection weights')
    return PreparedWeight(weight, _version(weight), parts, swa_prefix)


@torch.inference_mode()
def prepare_for_worker(worker, *, enable=False):
    """Prepare on the owning rank before capture, including an RSIPod preflight."""
    global _enabled
    config = worker.vllm_config
    architectures = config.model_config.architectures or ()
    transfer = config.kv_transfer_config
    if (not any(name.startswith('DeepseekV41') for name in architectures)
            or transfer is None
            or (transfer.kv_role != 'kv_consumer'
                and transfer.kv_connector != 'DecodeBenchConnector')
            or not torch.version.hip
            or torch.cuda.get_device_properties(worker.device).gcnArchName.split(':')[0] != 'gfx938'):
        return 0
    if _weights:
        if enable:
            _enabled = True
        return len(_weights)
    try:
        _, split = load_provider()
    except (ImportError, OSError, AttributeError, TypeError, ValueError, RuntimeError) as error:
        LOG.warning('TRA-102 using the existing mHC boundary: %s', error)
        return 0
    prepared = {}
    with torch.cuda.device(worker.device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError('TRA-102 weights must be prepared before graph capture')
        for layer in worker.get_model().modules():
            swa = getattr(getattr(layer, 'attn', None), 'swa_cache_layer', None)
            prefix = getattr(swa, 'prefix', None)
            if not isinstance(prefix, str):
                continue
            for name in ('hc_attn_fn', 'hc_ffn_fn'):
                weight = getattr(layer, name, None)
                if not isinstance(weight, torch.Tensor) or weight.device != worker.device:
                    continue
                try:
                    pack = prepare_weight(weight, prefix, split)
                except (TypeError, ValueError) as error:
                    LOG.warning('TRA-102 using the existing mHC boundary: %s', error)
                    return 0
                if pack is not None:
                    prepared[weight.data_ptr()] = pack
        if prepared:
            # Publish packs after all writes complete, including for future
            # capture streams. No event waits or packing inside the boundary.
            torch.cuda.current_stream().synchronize()
    _weights.update(prepared)
    _enabled = enable and bool(prepared)
    LOG.info('TRA-102 prepared %d LightOp BF16x3 projection weights', len(prepared))
    return len(prepared)


def invalidate_before_weight_update(enforce_eager):
    global _enabled
    if _weights and enabled() and not enforce_eager:
        raise RuntimeError('TRA-102 packed weights require a fresh graph after weight updates')
    _weights.clear()
    _enabled = False


@triton.jit
def _post_collapse(X, RES, POST, COMB, PREVIOUS, UPDATED, LAYER, H: tl.constexpr,
                   BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = col < H
    r = RES + row * 4 * H + col
    x = tl.load(X + row * H + col, mask, 0).to(tl.float32)
    r0 = tl.load(r, mask, 0).to(tl.float32)
    r1 = tl.load(r + H, mask, 0).to(tl.float32)
    r2 = tl.load(r + 2 * H, mask, 0).to(tl.float32)
    r3 = tl.load(r + 3 * H, mask, 0).to(tl.float32)
    layer = tl.full((BLOCK,), 0., tl.float32)
    for k in tl.static_range(4):
        c = COMB + row * 16 + k
        mixed = tl.fma(r0, tl.load(c), 0.)
        mixed = tl.fma(r1, tl.load(c + 4), mixed)
        mixed = tl.fma(r2, tl.load(c + 8), mixed)
        mixed = tl.fma(r3, tl.load(c + 12), mixed)
        # The Post product/add are separate, and projection/collapse consume
        # the rounded BF16 residual. Collapse uses the previous seam's gate.
        updated = (mixed + x * tl.load(POST + row * 4 + k)).to(tl.bfloat16)
        tl.store(UPDATED + (row * 4 + k) * H + col, updated, mask)
        layer += tl.load(PREVIOUS + row * 4 + k) * updated.to(tl.float32)
    tl.store(LAYER + row * H + col, layer.to(tl.bfloat16), mask)


def try_boundary(residual, fn, scale, base, previous, x, post_in, comb_in,
                 rms_eps, pre_eps, sinkhorn_eps, post_mult, repeat):
    """Return None before launch for unavailable, unprepared or ineligible calls."""
    if (not enabled() or not _weights or not fn.is_cuda or not 0 < residual.shape[0] <= MAX_ROWS
            or previous is None or post_mult != 2.0
            or not (2**-149 <= rms_eps <= _FP32_MAX and 2**-149 <= pre_eps <= _FP32_MAX)
            or not boundary_supported(residual, fn, scale, base, previous, x,
                                      post_in, comb_in, rms_eps, pre_eps,
                                      sinkhorn_eps, post_mult, repeat)
            or repeat > 2**31 - 1):
        return None
    pack = _weights.get(fn.data_ptr())
    if pack is None or _version(fn) != pack.version:
        return None

    from vllm.config import CUDAGraphMode
    from vllm.forward_context import get_forward_context, is_forward_context_available

    if not is_forward_context_available():
        return None
    context = get_forward_context()
    # V2 FULL capture runs the model under NONE. Use SWA's host metadata to
    # distinguish it from prefill; shared PIECEWISE graphs must keep Base.
    if (context.cudagraph_runtime_mode not in (CUDAGraphMode.NONE, CUDAGraphMode.FULL)
            or not isinstance(context.attn_metadata, dict)):
        return None
    swa = context.attn_metadata.get(pack.swa_prefix)
    rows, _, hidden = residual.shape
    if (swa is None or swa.num_prefills != 0 or swa.num_decodes <= 0
            or not 0 < swa.num_decode_tokens <= rows):
        return None

    updated, layer = torch.empty_like(residual), torch.empty_like(x)
    block = 256
    _post_collapse[(rows, triton.cdiv(hidden, block))](
        x, residual, post_in, comb_in, previous, updated, layer,
        hidden, block, num_warps=4, enable_fp_fusion=False)
    stats, _ = load_provider()
    pre, post, comb = stats(updated.view(rows, 4 * hidden), pack.parts,
                            scale, base, repeat, rms_eps, pre_eps, 4)
    return updated, post.unsqueeze(-1), comb, layer, pre
