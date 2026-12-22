# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""GPU parity and zero-persistent-memory tests for TRA-173 compressor prefill GEMM."""

import pytest
import torch

from hcu_adapter.kernels import compressor_gemm_triton


def _is_gfx938():
    if torch.version.hip is None or not torch.cuda.is_available():
        return False
    arch = torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName
    return arch.split(":", 1)[0] == "gfx938"


pytestmark = pytest.mark.skipif(
    not _is_gfx938(),
    reason="TRA-173 compressor GEMM GPU parity requires HIP gfx938 device",
)


@pytest.mark.parametrize(
    "m", [1, 30, 128, 256, 257, 511, 1024, 2048, 4096, 8192, 16384, 32768]
)
@pytest.mark.parametrize("n", [512, 1024])
def test_compressor_gemm_parity_and_zero_persistent_vram(m, n):
    gen = torch.Generator(device="cuda").manual_seed(173 + m + n)
    x = torch.randn((m, 5120), device="cuda", dtype=torch.bfloat16, generator=gen) * 0.25
    w = torch.randn((n, 5120), device="cuda", dtype=torch.bfloat16, generator=gen) * 0.25

    with torch.inference_mode():
        assert compressor_gemm_triton.supported(x, w)
        ref = torch.mm(x, w.T, out_dtype=torch.float32)

        # Warmup once so Triton JIT cache does not skew allocation check.
        warm = compressor_gemm_triton.bf16_to_fp32_mm(x, w)
        del warm
        torch.cuda.synchronize()

        before = torch.cuda.memory_allocated()
        got = compressor_gemm_triton.bf16_to_fp32_mm(x, w)
        torch.cuda.synchronize()
        after_out = torch.cuda.memory_allocated()
        assert got.shape == (m, n)
        assert got.dtype == torch.float32
        assert after_out - before <= got.numel() * got.element_size()

        del got
        torch.cuda.synchronize()
        assert torch.cuda.memory_allocated() == before

        got_cmp = compressor_gemm_triton.bf16_to_fp32_mm(x, w)
        torch.testing.assert_close(got_cmp, ref, rtol=1e-3, atol=5e-3)
        cos = torch.nn.functional.cosine_similarity(
            got_cmp.flatten().float(), ref.flatten().float(), dim=0
        )
        assert float(cos) > 0.99999


def test_compressor_gemm_bounds_and_guards():
    w = torch.randn((512, 5120), device="cuda", dtype=torch.bfloat16)
    with torch.inference_mode():
        assert not compressor_gemm_triton.supported(
            torch.empty((0, 5120), device="cuda", dtype=torch.bfloat16), w
        )
        assert not compressor_gemm_triton.supported(
            torch.empty((32769, 5120), device="cuda", dtype=torch.bfloat16), w
        )
        assert not compressor_gemm_triton.supported(
            torch.empty((512, 5120), device="cuda", dtype=torch.bfloat16)[::2], w
        )
