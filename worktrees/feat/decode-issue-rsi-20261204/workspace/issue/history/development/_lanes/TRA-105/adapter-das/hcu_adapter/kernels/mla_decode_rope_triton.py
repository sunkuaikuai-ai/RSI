# SPDX-License-Identifier: Apache-2.0
"""Native BF16 inverse RoPE together with empty-row writeback."""
from __future__ import annotations

import logging
import os

import torch
from hcu_adapter.operator_contracts import supports_operator_contract

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None

_LOG = logging.getLogger('vllm.hcu_adapter')
_qualified_inverse_rope = set()
_preflight = {'refusal': None}


def inverse_rope_refusal():
    """Why the last preflight in this process refused the fused writeback; None if it did not."""
    return _preflight['refusal']


def _refuse(inputs, output, expected, rows, heads, with_extra):
    differing = int((output.view(torch.uint8) != expected.view(torch.uint8)).sum().item())
    _preflight['refusal'] = '%s: %d of %d output bytes differ from vLLM Core (rows=%d heads=%d extra=%s)' % (
        inputs, differing, output.numel() * 2, rows, heads, with_extra)
    _LOG.warning('HCU inverse RoPE preflight output differs from vLLM Core -- %s; fused writeback refused',
                 _preflight['refusal'])


def _native_entries(native):
    return (getattr(native, '_inverse_rope_gptj_kernel', None),
            getattr(native, 'rocm_inverse_rope_rows_', None))


def _native_matches(device):
    from vllm.v1.attention.ops import rocm_aiter_mla_sparse as native

    entries = _native_entries(native)
    return all(callable(entry) for entry in entries) and (
        (os.getpid(), device, *entries) in _qualified_inverse_rope
        or supports_operator_contract(native, 'mla_bf16_inverse_rope'))


if triton is not None:
    from .mla_decode_rope_tiles_triton import _mask_copy_inverse_rope_heads

    @triton.jit
    def _mask_copy_inverse_rope(Result, Output, Main, Extra, Positions, CS,
                                HEADS: tl.constexpr, HAS_EXTRA: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        head = tl.program_id(1)
        base = (row * HEADS + head) * 512
        count = tl.load(Main + row)
        if HAS_EXTRA:
            count += tl.load(Extra + row)
        n = tl.arange(0, 512)
        value = tl.load(Result + base + n, (n < 448) & (count > 0), other=0.)
        tl.store(Output + base + n, value, n < 448)
        pos = tl.load(Positions + row).to(tl.int64)
        k = tl.arange(0, 32)
        a = tl.load(Result + base + 448 + 2 * k, count > 0, other=0.).to(tl.float32)
        b = tl.load(Result + base + 448 + 2 * k + 1, count > 0, other=0.).to(tl.float32)
        cos = tl.load(CS + pos * 64 + k)
        sin = tl.load(CS + pos * 64 + 32 + k)
        # Keep the native expression and default fused arithmetic.
        # Empty rows rotate positive BF16 zeros too, preserving signed zeros.
        even = a * cos + b * sin
        odd = b * cos - a * sin
        tl.store(Output + base + 448 + 2 * k, even.to(tl.bfloat16))
        tl.store(Output + base + 448 + 2 * k + 1, odd.to(tl.bfloat16))


@torch.inference_mode()
def qualify_inverse_rope(device):
    """Check the installed inverse RoPE against fused BF16 writeback before capture."""
    from vllm.v1.attention.ops import rocm_aiter_mla_sparse as native

    device = torch.device(device)
    if triton is None or device.type != 'cuda':
        return False
    if device.index is None:
        device = torch.device('cuda', torch.cuda.current_device())
    if getattr(torch.cuda.get_device_properties(device), 'gcnArchName', '').split(':')[0] != 'gfx938':
        return False
    entries = _native_entries(native)
    if not all(callable(entry) for entry in entries):
        return False
    if _native_matches(device):
        return True
    with torch.cuda.device(device):
        if torch.cuda.is_current_stream_capturing():
            return False
        try:
            angle = torch.arange(256 * 32, device=device, dtype=torch.float32).reshape(256, 32) / 61
            cos_sin = torch.cat((angle.cos(), angle.sin()), dim=1)
            for rows, heads in ((1, 64), (8, 128), (48, 64), (64, 128), (256, 64), (256, 128)):
                # Include every BF16 encoding at the largest shape.
                bits = torch.arange(rows * heads * 512, device=device, dtype=torch.int32)
                result = bits.to(torch.int16).view(torch.bfloat16).reshape(rows, heads, 512)
                output = torch.empty_like(result)
                row = torch.arange(rows, device=device, dtype=torch.int32)
                for with_extra in (False, True):
                    main = row % 3 - 1
                    extra = row % 2 if with_extra else None
                    live = main > 0 if extra is None else main + extra > 0
                    positions = (255 - row).to(torch.int64) if with_extra else 255 - row
                    expected = torch.where(live[:, None, None], result, 0.)
                    entries[1](expected, positions, cos_sin, 64)
                    _mask_copy_inverse_rope_heads[(rows, triton.cdiv(heads,16))](
                        result, output, main, extra, positions, cos_sin,
                        heads, with_extra, 16, num_warps=4)
                    if not torch.equal(output.view(torch.uint8), expected.view(torch.uint8)):
                        _refuse('deterministic angles', output, expected, rows, heads, with_extra)
                        return False
            # The deterministic angles above do not reach the inputs on which the fused
            # kernel and vLLM Core disagree on some gfx938 nodes (K8s L1 lane,
            # 2026-12-03: 1-ULP odd-lane differences for m >= 17 only; not reproduced
            # on the validation hosts, cause not established). Seeded random angles and
            # inputs make the preflight see the arithmetic the serving path sees; a
            # mismatch refuses the fused writeback instead of surfacing later.
            generator = torch.Generator(device=device).manual_seed(231211)
            for rows, heads in ((17, 64), (42, 128), (129, 64), (256, 128)):
                angle = torch.randn(512, 32, device=device, generator=generator)
                cos_sin = torch.cat((angle.cos(), angle.sin()), dim=1)
                for with_extra in (False, True):
                    result = (torch.randn(rows, heads, 512, device=device, dtype=torch.float32,
                                          generator=generator) * .25).to(torch.bfloat16)
                    output = torch.empty_like(result)
                    main = torch.randint(-1, 3, (rows,), device=device, dtype=torch.int32,
                                         generator=generator)
                    extra = (torch.randint(0, 3, (rows,), device=device, dtype=torch.int32,
                                           generator=generator) if with_extra else None)
                    positions = torch.randint(0, 512, (rows,), device=device, dtype=torch.int64,
                                              generator=generator)
                    live = main > 0 if extra is None else main + extra > 0
                    expected = torch.where(live[:, None, None], result, 0.)
                    entries[1](expected, positions, cos_sin, 64)
                    _mask_copy_inverse_rope_heads[(rows, triton.cdiv(heads,16))](
                        result, output, main, extra, positions, cos_sin,
                        heads, with_extra, 16, num_warps=4)
                    if not torch.equal(output.view(torch.uint8), expected.view(torch.uint8)):
                        _refuse('random angles', output, expected, rows, heads, with_extra)
                        return False
        except (AttributeError, OSError, TypeError, ValueError, RuntimeError) as error:
            _preflight['refusal'] = 'preflight unavailable: %s' % error
            _LOG.warning('HCU inverse RoPE preflight unavailable: %s', error)
            return False
    _preflight['refusal'] = None
    _qualified_inverse_rope.add((os.getpid(), device, *entries))
    _LOG.info('HCU fused MLA inverse RoPE writeback admitted after native preflight')
    return True


def decode_hip_inverse_max_m():
    try:
        return min(252, int(os.getenv("HCU_DSV41_TRA105_INV_ROPE_MAX_M", "0")))
    except ValueError:
        return 0


@torch.inference_mode()
def prepare_decode_hip_inverse(original, device, heads):
    """Prepare the existing plugin extension and verify Core bytes before capture."""
    from hcu_vllm_das.inverse_rope_hcu import prepare_operator

    operator = prepare_operator(original, device)

    def matches(x, positions, table):
        ref, out = x.clone(), x.clone()
        original(ref, positions, table, 64)
        operator(out[..., -64:], positions, table)
        return torch.equal(ref.view(torch.int16), out.view(torch.int16))

    # Replay the grouped writeback preflight's first two seeded geometries,
    # including the archived H128/M42 cancellation mismatch on the DP2 trace.
    rng = torch.Generator(device=device).manual_seed(231211)
    for rows, width in ((17, 64), (42, 128)):
        angle = torch.randn((512, 32), device=device, generator=rng)
        cos_sin = torch.cat((angle.cos(), angle.sin()), dim=1)
        for with_extra in (False, True):
            x = (torch.randn((rows, width, 512), device=device, generator=rng) * .25).bfloat16()
            main = torch.randint(-1, 3, (rows,), device=device, dtype=torch.int32, generator=rng)
            if with_extra:
                main += torch.randint(0, 3, (rows,), device=device, dtype=torch.int32, generator=rng)
            positions = torch.randint(0, 512, (rows,), device=device, dtype=torch.int64, generator=rng)
            if width == heads and not matches(torch.where(main[:, None, None] > 0, x, 0.),
                                               positions, cos_sin):
                return None

    rng = torch.Generator(device=device).manual_seed(105)
    angle = torch.randn((512, 32), device=device, generator=rng)
    cos_sin = torch.cat((angle.cos(), angle.sin()), dim=1)
    for rows in (6, 42, 252):
        x = torch.randn((rows, heads, 512), device=device, generator=rng).bfloat16()
        x[0].zero_()
        x[1, :, 448::2] = -0.0
        for dtype in (torch.int32, torch.int64):
            positions = torch.arange(rows, device=device, dtype=dtype) * 2
            if not matches(x, positions, cos_sin):
                return None
    return operator


def try_decode_hip_inverse(output, positions, cos_sin, rope_head_dim):
    """Use the existing HIP tail rotation after native BF16 mask/copy."""
    if (not 6 <= output.shape[0] <= decode_hip_inverse_max_m()
            or positions is None or cos_sin is None or rope_head_dim != 64):
        return False
    try:
        from hcu_vllm_das.inverse_rope_hcu import eligible
        from vllm.v1.attention.ops.rocm_aiter_mla_sparse import rocm_inverse_rope_rows_
    except (ImportError, OSError):
        return False
    if (not eligible(output, positions, cos_sin, rope_head_dim)
            or output.shape[1:] not in ((64, 512), (128, 512))
            or cos_sin.shape[0] <= 0):
        return False
    # try_mask_copy already admitted contiguous gfx938 tensors. Cache both
    # outcomes per worker and Core function. Capture never builds or probes.
    cache = _preflight.setdefault("decode_hip_operators", {})
    key = (os.getpid(), output.device, output.shape[1], rocm_inverse_rope_rows_)
    if key not in cache:
        from triton.errors import TritonError

        with torch.cuda.device(output.device):
            if torch.cuda.is_current_stream_capturing():
                return False
            try:
                cache[key] = prepare_decode_hip_inverse(
                    rocm_inverse_rope_rows_, output.device, output.shape[1])
            except torch.cuda.OutOfMemoryError:
                raise
            except (ImportError, OSError, RuntimeError, TypeError, ValueError, TritonError) as error:
                _LOG.warning("HCU Decode HIP inverse RoPE unavailable: %s", error)
                cache[key] = None
        if cache[key] is None:
            _LOG.warning("HCU Decode HIP inverse RoPE refused on %s H=%s", key[1], key[2])
    operator = cache[key]
    if operator is None:
        return False
    operator(output[..., -64:], positions, cos_sin)
    return True


def try_mask_copy_rope(result, output, main_lens, extra_lens, positions, cos_sin):
    if triton is None or positions is None or cos_sin is None:
        return False
    tensors = (result, output, main_lens, positions, cos_sin) + (() if extra_lens is None else (extra_lens,))
    if (result.ndim != 3 or not 0 < result.shape[0] <= 256
            or result.shape[1:] not in ((64, 512), (128, 512))
            or output is None or output.shape != result.shape
            or result.dtype != torch.bfloat16 or output.dtype != torch.bfloat16
            or not all(t.is_cuda and t.device == result.device and t.is_contiguous() for t in tensors)
            or main_lens.shape != (result.shape[0],) or main_lens.dtype != torch.int32
            or (extra_lens is not None and (extra_lens.shape != main_lens.shape or extra_lens.dtype != torch.int32))
            or positions.shape != main_lens.shape or positions.dtype not in (torch.int32, torch.int64)
            or cos_sin.ndim != 2 or cos_sin.shape[0] == 0
            or cos_sin.shape[1] != 64 or cos_sin.dtype != torch.float32):
        return False
    if getattr(torch.cuda.get_device_properties(result.device), 'gcnArchName', '').split(':')[0] != 'gfx938':
        return False
    if not _native_matches(result.device):
        return False
    _mask_copy_inverse_rope_heads[(result.shape[0], triton.cdiv(result.shape[1],16))](
        result, output, main_lens, extra_lens, positions, cos_sin,
        result.shape[1], extra_lens is not None, 16, num_warps=4)
    return True
