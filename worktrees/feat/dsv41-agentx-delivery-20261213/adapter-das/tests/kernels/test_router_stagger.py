# SPDX-License-Identifier: Apache-2.0
"""Deterministic Split-K BF16->FP32 router projection across variable rows and Graph replays."""
import pytest
import torch

from hcu_adapter.kernels.router_stagger_triton import project, supported


@pytest.mark.parametrize(
    "m",
    [0, 1, 2, 3, 4, 5, 6, 12, 18, 24, 30, 36, 42, 48, 60, 64, 120, 252],
)
@torch.inference_mode()
def test_splitk_router_fp32_parity_and_determinism(m):
    if not torch.cuda.is_available():
        pytest.skip("HCU required")
    if torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx938":
        pytest.skip("Qualified gfx938 required")
    torch.manual_seed(231141 + m)
    x = torch.randn(m, 5120, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(384, 5120, device="cuda", dtype=torch.bfloat16)
    assert supported(x, w)
    if not m:
        y = project(x, w)
        assert y.shape == (0, 384) and y.dtype == torch.float32
        return
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        project(x, w)
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        out = project(x, w)
    for amplitude in (0.01, 0.25, 8.0):
        x.normal_(std=amplitude)
        w.normal_(std=0.014)
        w[:192].copy_(w[0].expand(192, -1))
        before = x.clone()
        weight_before = w.clone()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            graph.replay()
            first = out.clone()
            graph.replay()
        stream.synchronize()
        assert torch.isfinite(out).all()
        torch.testing.assert_close(out, first, rtol=0, atol=0)
        ref64 = (x.double() @ w.double().T).float()
        blas = torch.mm(x, w.T, out_dtype=torch.float32)
        err_ours = (out - ref64).abs().max().item()
        err_blas = (blas - ref64).abs().max().item()
        assert err_ours <= max(err_blas, 1e-5 * max(amplitude, 1.0))
        torch.testing.assert_close(before, x, rtol=0, atol=0)
        torch.testing.assert_close(weight_before, w, rtol=0, atol=0)


@torch.inference_mode()
def test_unsupported_cpu_shape_and_dtype():
    assert not supported(
        torch.zeros(7, 5120, dtype=torch.bfloat16),
        torch.zeros(384, 5120, dtype=torch.bfloat16),
    )
    assert not supported(
        torch.zeros(257, 5120, dtype=torch.bfloat16),
        torch.zeros(384, 5120, dtype=torch.bfloat16),
    )
