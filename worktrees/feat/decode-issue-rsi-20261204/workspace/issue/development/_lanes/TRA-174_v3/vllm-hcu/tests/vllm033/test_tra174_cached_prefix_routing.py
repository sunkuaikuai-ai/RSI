# SPDX-License-Identifier: Apache-2.0
"""CPU routing tests for TRA-174_v3 cached-prefix Scheme-A priority in _int8_o_proj."""
from types import SimpleNamespace as NS

import torch

from hcu_vllm_das.quantization import v41_int8_projections as grouped


def _build_owner(monkeypatch, events, *, quantized_return):
    from vllm.model_executor.kernels.linear.scaled_mm import triton as scaled_mm_triton
    from vllm.model_executor.layers.linear import RowParallelLinear
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
        CompressedTensorsLinearMethod,
    )
    from vllm.model_executor.layers.quantization.compressed_tensors.schemes.compressed_tensors_w8a8_int8 import (
        CompressedTensorsW8A8Int8,
    )
    from vllm.models.deepseek_v41.amd import rocm

    kernel_obj = scaled_mm_triton.TritonInt8ScaledMMLinearKernel.__new__(
        scaled_mm_triton.TritonInt8ScaledMMLinearKernel
    )
    kernel_obj.layer_param_names = (
        'weight', 'weight_scale', 'input_scale', 'input_zero_point', 'azp_adj'
    )
    scheme_obj = CompressedTensorsW8A8Int8.__new__(CompressedTensorsW8A8Int8)
    scheme_obj.strategy = 'channel'
    scheme_obj.is_static_input_scheme = False
    scheme_obj.input_symmetric = True
    scheme_obj.kernel = kernel_obj
    method_obj = CompressedTensorsLinearMethod.__new__(CompressedTensorsLinearMethod)

    wo_b = RowParallelLinear.__new__(RowParallelLinear)
    torch.nn.Module.__init__(wo_b)
    wo_b.bias = None
    wo_b.return_bias = False
    wo_b.skip_bias_add = False
    wo_b.input_is_parallel = True
    wo_b.tp_size = 1
    wo_b.tp_rank = 0
    wo_b.reduce_results = False
    wo_b.input_scale = None
    wo_b.input_zero_point = None
    wo_b.azp_adj = None
    wo_b.quant_method = method_obj
    wo_b.scheme = scheme_obj
    wo_b.weight = torch.zeros((8192, 16), dtype=torch.int8)
    wo_b.weight_scale = torch.ones((16, 1), dtype=torch.float32)

    owner = object.__new__(rocm.DeepseekV41ROCMAiterMLAAttention)
    torch.nn.Module.__init__(owner)
    owner.n_local_heads = 2
    owner.n_local_groups = 2
    owner.wo_a = NS(
        weight=torch.zeros((8192, 4), dtype=torch.int8),
        weight_scale=torch.ones((8192, 1)),
    )
    owner.wo_b = wo_b
    owner._wo_b_scale = None
    owner._hcu_grouped_int8 = NS(
        grouped_projection_quantized=lambda *a: (
            events.append('quantized') or quantized_return
        ),
        try_grouped_projection=lambda *a: (
            events.append('cached_prefix')
            or torch.full((2, 2, 4096), 2.0, dtype=torch.bfloat16)
        ),
        grouped_projection=lambda *a: (
            events.append('grouped')
            or torch.full((2, 2, 4096), 3.0, dtype=torch.bfloat16)
        ),
    )

    monkeypatch.setattr(
        grouped, 'active_prefill_pages',
        lambda: NS(complete_prompts=True, has_cached_prefix=True),
    )
    monkeypatch.setattr(
        scaled_mm_triton.ops, 'scaled_int8_quant',
        lambda inp, *a, **kw: (
            events.append('consumer_quant')
            or (inp.to(torch.int8), torch.ones((2, 1)), None)
        ),
    )
    monkeypatch.setattr(
        torch.ops, 'vllm',
        NS(int8_scaled_mm_func=lambda *a: (
            events.append('scaled_mm')
            or torch.ones((2, 16), dtype=torch.bfloat16)
        )),
    )
    return owner, wo_b


def test_cached_prefix_prefers_quantized_scheme_a_before_try_grouped(monkeypatch):
    events = []
    q_ret = (torch.zeros((2, 8192), dtype=torch.int8), torch.ones((2, 1)))
    owner, _ = _build_owner(monkeypatch, events, quantized_return=q_ret)
    x = torch.zeros((2, 2, 4), dtype=torch.bfloat16)

    out = grouped._int8_o_proj(owner, x, None)
    assert out.shape == (2, 16)
    assert events == ['quantized', 'scaled_mm']


def test_cached_prefix_falls_back_to_try_grouped_when_quantized_returns_none(monkeypatch):
    events = []
    owner, _ = _build_owner(monkeypatch, events, quantized_return=None)
    x = torch.zeros((2, 2, 4), dtype=torch.bfloat16)

    out = grouped._int8_o_proj(owner, x, None)
    assert out.shape == (2, 16)
    assert events == ['quantized', 'cached_prefix', 'consumer_quant', 'scaled_mm']


def test_cached_prefix_falls_back_to_try_grouped_when_hook_blocks_bypass(monkeypatch):
    events = []
    q_ret = (torch.zeros((2, 8192), dtype=torch.int8), torch.ones((2, 1)))
    owner, wo_b = _build_owner(monkeypatch, events, quantized_return=q_ret)
    x = torch.zeros((2, 2, 4), dtype=torch.bfloat16)

    handle = wo_b.register_forward_hook(
        lambda mod, inp, output: events.append('module_hook') or (output + 5)
    )
    try:
        out = grouped._int8_o_proj(owner, x, None)
        assert torch.all(out == 6)
        assert events == ['cached_prefix', 'consumer_quant', 'scaled_mm', 'module_hook']
    finally:
        handle.remove()
