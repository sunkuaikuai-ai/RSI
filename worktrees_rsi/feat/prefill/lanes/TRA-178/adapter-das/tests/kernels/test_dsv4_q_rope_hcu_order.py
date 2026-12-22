# SPDX-License-Identifier: Apache-2.0
"""The fused DSV4 Q RoPE store is bitwise the Triton RoPE it replaces.

Upstream holds that contract with rtol = atol = 0
(test/registered/kernels/ops/attention/test_dsv4_q_rope_store.py) and orders the
HIP kernel like the gfx950 Triton contraction: sine product rounded, then one fma
with the cosine. Whether Triton contracts ``x * cos -/+ x * sin`` at all is a
codegen decision that moved between DTK Triton builds (11-25: no contraction;
12-03: ``v_pk_fma_f32`` in the flat kernel), so both sides are pinned to the
rounded-products order: jit_dpskmeta stages it for the HIP kernel and
dsv4_rope_fp_fusion launches the Triton kernels with fp fusion off. Both Triton
paths are references here: with the batched flag on (3D input takes the flat
kernel) and off (per-token kernel) -- under the CUDA seam ``is_hip()`` reads
False, so upstream's own test runs the flag-off path. These are the upstream
shapes on which the two orders showed: about 2 in 100000 of the rope elements,
one bf16 ULP apart.
"""
import sys

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='HCU required')

if not any(name == 'sglang' or name.startswith(('sglang.', 'hcu_adapter.bridges.')) for name in sys.modules):
    pytestmark = pytest.mark.skip(reason='needs the sglang bridge (HCU_ADAPTER_HOST=sglang): '
                                         'the staged JIT source carries the product order')


def _entries():
    """v0.5.23 and v1.0.0 keep both modules under dsv4/; v0.5.22 has them flat."""
    try:
        from sglang.kernels.ops.attention.dsv4 import rope
        from sglang.kernels.ops.attention.dsv4.norm_rope import (
            fused_q_norm_rope,
            fused_rope_inplace,
        )
    except ImportError:
        from sglang.kernels.ops.attention import deepseek_v4_rope as rope
        from sglang.kernels.ops.attention.dsv4.elementwise import (
            fused_q_norm_rope,
            fused_rope_inplace,
        )
    return rope, fused_q_norm_rope, fused_rope_inplace


def _freqs():
    return torch.polar(torch.ones(8192, 32, device='cuda'), torch.randn(8192, 32, device='cuda'))


@pytest.mark.parametrize('rows,heads', [(4095, 16), (4095, 32), (65536, 16)])
@pytest.mark.parametrize('position_dtype', [torch.int32, torch.int64])
@pytest.mark.parametrize('batched', [True, False], ids=['flat', 'contig'])
def test_fused_store_is_bitwise_the_triton_rope(rows, heads, position_dtype, batched):
    rope, fused_q_norm_rope, fused_rope_inplace = _entries()
    previous = rope._USE_BATCHED_ROPE
    rope.set_batched_rope(batched)
    try:
        # the upstream test's seed and shapes
        torch.manual_seed(911)
        freqs = _freqs()
        q = torch.randn(rows, heads + 1, 512, device='cuda', dtype=torch.bfloat16)[:, :heads]
        padding = torch.full((rows, 64, 512), 7.0, device='cuda', dtype=q.dtype)
        output = padding[:, :heads]
        positions = torch.randint(0, 8192, (rows,), device='cuda', dtype=position_dtype)
        original, expected = q.clone(), q.clone()
        fused_rope_inplace(expected[..., 448:], None, freqs, positions)
        fused_q_norm_rope(q, output, None, freqs, positions)
        torch.testing.assert_close(output.view(torch.uint8), expected.view(torch.uint8), rtol=0, atol=0)
        assert torch.equal(q, original)
        assert (padding[:, heads:] == 7).all().item()
    finally:
        rope.set_batched_rope(previous)


@pytest.mark.parametrize('rows', [6, 4097])
@pytest.mark.parametrize('batched', [True, False], ids=['flat', 'contig'])
def test_fused_store_matches_the_triton_rope_under_graph_replay(rows, batched):
    rope, fused_q_norm_rope, fused_rope_inplace = _entries()
    previous = rope._USE_BATCHED_ROPE
    rope.set_batched_rope(batched)
    try:
        q = torch.randn(rows, 16, 512, device='cuda', dtype=torch.bfloat16)
        output = torch.zeros(rows, 64, 512, device='cuda', dtype=q.dtype)[:, :16]
        freqs = _freqs()
        positions = torch.arange(rows, device='cuda') % 8192
        fused_q_norm_rope(q, output, None, freqs, positions)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            fused_q_norm_rope(q, output, None, freqs, positions)
        for _ in range(3):
            q.normal_()
            positions.random_(0, 8192)
            graph.replay()
            expected = q.clone()
            fused_rope_inplace(expected[..., 448:], None, freqs, positions)
            torch.testing.assert_close(output.view(torch.uint8), expected.view(torch.uint8), rtol=0, atol=0)
    finally:
        rope.set_batched_rope(previous)
