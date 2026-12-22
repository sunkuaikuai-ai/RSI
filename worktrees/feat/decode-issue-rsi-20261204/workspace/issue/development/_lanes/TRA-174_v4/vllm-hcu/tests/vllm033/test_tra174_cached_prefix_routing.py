# SPDX-License-Identifier: Apache-2.0
"""CPU routing tests for TRA-174 cached-prefix and WO-B consumption."""
import importlib.util
from pathlib import Path
from types import MethodType, SimpleNamespace as NS

import pytest
import torch

from hcu_vllm_das.quantization import v41_int8_projections as grouped


source = (Path(__file__).resolve().parents[2] / 'adapter_extension/src/hcu_vllm_das'
          / 'quantization/v41_int8_projections.py')
if Path(grouped.__file__).resolve() != source:
    # In a sparse lane only the dependencies come from the installed package.
    spec = importlib.util.spec_from_file_location('hcu_vllm_das.quantization._lane_projections', source)
    grouped = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(grouped)


def _build_owner(monkeypatch, events, *, quantized_return, rows=2048, cached=True):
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
    owner.n_local_heads = 8
    owner.n_local_groups = 8
    owner.wo_a = NS(
        weight=torch.zeros((1, 4096), dtype=torch.int8).expand(8192, -1),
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
            or torch.full((1, 8, 1024), 2.0, dtype=torch.bfloat16).expand(rows, -1, -1)
        ),
        grouped_projection=lambda *a: (
            events.append('grouped')
            or torch.full((1, 8, 1024), 3.0, dtype=torch.bfloat16).expand(rows, -1, -1)
        ),
    )

    monkeypatch.setattr(
        grouped, 'active_prefill_pages',
        lambda: NS(complete_prompts=True, has_cached_prefix=cached),
    )
    monkeypatch.setattr(
        scaled_mm_triton.ops, 'scaled_int8_quant',
        lambda inp, *a, **kw: (
            events.append('consumer_quant')
            or (inp.to(torch.int8), torch.ones((rows, 1)), None)
        ),
    )
    monkeypatch.setattr(
        torch.ops, 'vllm',
        NS(int8_scaled_mm_func=lambda *a: (
            events.append('scaled_mm')
            or torch.ones((rows, 16), dtype=torch.bfloat16)
        )),
    )
    return owner, wo_b


def test_cached_prefix_prefers_quantized_scheme_a_before_try_grouped(monkeypatch):
    events = []
    q_ret = (torch.zeros((2048, 8192), dtype=torch.int8), torch.ones((2048, 1)))
    owner, _ = _build_owner(monkeypatch, events, quantized_return=q_ret)
    x = torch.zeros((1, 8, 4096), dtype=torch.bfloat16).expand(2048, -1, -1)

    out = grouped._int8_o_proj(owner, x, None)
    assert out.shape == (2048, 16)
    assert events == ['quantized', 'scaled_mm']


def test_cached_prefix_falls_back_to_try_grouped_when_quantized_returns_none(monkeypatch):
    events = []
    owner, _ = _build_owner(monkeypatch, events, quantized_return=None)
    x = torch.zeros((1, 8, 4096), dtype=torch.bfloat16).expand(2048, -1, -1)

    out = grouped._int8_o_proj(owner, x, None)
    assert out.shape == (2048, 16)
    assert events == ['quantized', 'cached_prefix', 'consumer_quant', 'scaled_mm']


@pytest.mark.parametrize('global_hook', [False, True])
def test_cached_prefix_falls_back_to_try_grouped_when_hook_blocks_bypass(monkeypatch, global_hook):
    events = []
    q_ret = (torch.zeros((2048, 8192), dtype=torch.int8), torch.ones((2048, 1)))
    owner, wo_b = _build_owner(monkeypatch, events, quantized_return=q_ret)
    x = torch.zeros((1, 8, 4096), dtype=torch.bfloat16).expand(2048, -1, -1)

    def hook(mod, inp, output):
        if mod is wo_b:
            events.append('module_hook')
            return output + 5

    register = torch.nn.modules.module.register_module_forward_hook if global_hook else wo_b.register_forward_hook
    handle = register(hook)
    try:
        out = grouped._int8_o_proj(owner, x, None)
        assert torch.all(out == 6)
        assert events == ['cached_prefix', 'consumer_quant', 'scaled_mm', 'module_hook']
    finally:
        handle.remove()


@pytest.mark.parametrize('rows', [2048, 4096])
@pytest.mark.parametrize('cached', [False, True])
def test_scheme_override_consumes_original_wo_a_and_restores_fast_path(monkeypatch, rows, cached):
    events = []
    quantized = (torch.zeros((rows, 8192), dtype=torch.int8), torch.ones((rows, 1)))
    owner, wo_b = _build_owner(monkeypatch, events, quantized_return=quantized,
                               rows=rows, cached=cached)
    x = torch.zeros((1, 8, 4096), dtype=torch.bfloat16).expand(rows, -1, -1)
    native = wo_b.scheme.apply_weights

    def custom(scheme, layer, value, bias=None):
        assert scheme is wo_b.scheme and layer is wo_b
        assert value.shape == (rows, 8192)
        assert value[0, 0].item() == (2 if cached else 3)
        events.append('custom_scheme')
        return native(layer, value, bias) + 17

    with monkeypatch.context() as patch:
        patch.setattr(wo_b.scheme, 'apply_weights', MethodType(custom, wo_b.scheme))
        out = grouped._int8_o_proj(owner, x, None)
        assert out.shape == (rows, 16) and torch.all(out == 18)
        assert events == ['cached_prefix' if cached else 'grouped', 'custom_scheme',
                          'consumer_quant', 'scaled_mm']
    events.clear()
    out = grouped._int8_o_proj(owner, x, None)
    assert out.shape == (rows, 16) and torch.all(out == 1)
    assert events == ['quantized', 'scaled_mm']
