# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Capture must use warmed resources without compiling or touching disk."""
from contextlib import nullcontext
from functools import lru_cache
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from hcu_adapter.kernels import int8_scaled_mm_cpp as provider


@pytest.fixture
def runtime(monkeypatch):
    device = torch.device('cuda:1')

    def tensor(shape, dtype):
        return NS(is_cuda=True, device=device, dtype=dtype, ndim=len(shape),
                  shape=shape, is_contiguous=lambda: True,
                  numel=lambda: shape[0], data_ptr=lambda: 1234)

    output = tensor((7, 192), torch.bfloat16)
    library = NS(hcu_int8_lt_run=Mock(return_value=1), plan_root='unused')
    load = Mock(return_value=library)
    cached = lru_cache(maxsize=1)(load)
    monkeypatch.setattr(provider, '_library', cached)
    monkeypatch.setattr(provider, '_device_supported', lambda _: True)
    monkeypatch.setattr(torch.cuda, 'device', lambda _: nullcontext())
    monkeypatch.setattr(torch.cuda, 'is_current_stream_capturing', lambda: True)
    monkeypatch.setattr(torch.cuda, 'current_stream', lambda _: NS(cuda_stream=9876))
    monkeypatch.setattr(torch, 'empty', lambda *a, **kw: output)
    directory = Mock(side_effect=AssertionError('capture accessed plan directory'))
    monkeypatch.setattr(provider, '_plan_directory', directory)
    args = (tensor((7, 256), torch.int8), tensor((192, 256), torch.int8),
            tensor((7, 1), torch.float32), tensor((192, 1), torch.float32))
    return NS(args=args, output=output, library=library, load=load, cached=cached,
              directory=directory)


def test_cold_capture_does_not_load_library(runtime):
    assert provider.try_scaled_mm(*runtime.args) is None
    runtime.load.assert_not_called()
    runtime.directory.assert_not_called()


@pytest.mark.parametrize('result', [0, 1, -1])
def test_warm_capture_uses_capture_only_abi(runtime, result):
    runtime.cached()
    runtime.library.hcu_int8_lt_run.return_value = result
    if result < 0:
        with pytest.raises(RuntimeError, match='execution failed'):
            provider.try_scaled_mm(*runtime.args)
    else:
        assert provider.try_scaled_mm(*runtime.args) is (runtime.output if result else None)
    assert runtime.library.hcu_int8_lt_run.call_args.args[-3:] == (9876, b'', 0)
    runtime.load.assert_called_once()
    runtime.directory.assert_not_called()


def test_offline_tuning_stays_forbidden_during_capture(runtime):
    with pytest.raises(RuntimeError, match='outside graph capture'):
        provider.try_scaled_mm(*runtime.args, tune=True)
    runtime.load.assert_not_called()


def test_int8_hip_gemm_offset_bounds_and_launch_error_contracts(monkeypatch):
    import sys
    from hcu_adapter.bridges import vllm_scaled_mm as bridge
    from hcu_adapter.kernels import int8_hip_gemm_cpp as hip_gemm

    assert hip_gemm.select_kernel_id(32, 512, 1 << 27) is None
    assert hip_gemm.select_kernel_id(32, 512, 1 << 25) is None
    assert hip_gemm.select_kernel_id(2, 513, 512) == 0
    assert hip_gemm.select_kernel_id(2, 10241, 512) == 3

    a = torch.zeros((2, 512), dtype=torch.int8)
    w = torch.zeros((512, 512), dtype=torch.int8)
    sa = torch.ones((2, 1), dtype=torch.float32)
    sw = torch.ones((512, 1), dtype=torch.float32)

    class CudaTensor(torch.Tensor):
        @property
        def is_cuda(self):
            return True

        @property
        def device(self):
            return torch.device('cuda:0')

    monkeypatch.setenv('HCU_INT8_HIP_GEMM', '1')
    monkeypatch.setattr(hip_gemm, '_device_supported', lambda _: True)
    monkeypatch.setattr(torch.cuda, 'current_stream', lambda _: NS(cuda_stream=9876))
    monkeypatch.setattr(
        torch, 'empty',
        lambda shape, **kw: torch.Tensor._make_subclass(CudaTensor, torch.zeros(shape, dtype=kw['dtype'])),
    )

    ta = torch.Tensor._make_subclass(CudaTensor, a)
    tw = torch.Tensor._make_subclass(CudaTensor, w)
    tsa = torch.Tensor._make_subclass(CudaTensor, sa)
    tsw = torch.Tensor._make_subclass(CudaTensor, sw)

    fake_lib = NS(hcu_int8_hip_run=Mock(return_value=-1))
    monkeypatch.setattr(hip_gemm, '_compile_or_load_library', lambda: fake_lib)
    assert hip_gemm.try_hip_scaled_mm(ta, tw, tsa, tsw) is None

    fake_lib.hcu_int8_hip_run.return_value = 9
    with pytest.raises(RuntimeError, match='kernel_id=0.*shape=\\(2, 512, 512\\).*hipError=9'):
        hip_gemm.try_hip_scaled_mm(ta, tw, tsa, tsw)

    # F-010 preservation: _piecewise_capture_group returns 1 inside BreakableCUDAGraphCapture or PIECEWISE context.
    monkeypatch.setitem(
        sys.modules,
        'vllm.compilation.breakable_cudagraph',
        NS(BreakableCUDAGraphCapture=NS(is_active=lambda: True)),
    )
    assert bridge._piecewise_capture_group() == 1
    monkeypatch.setitem(
        sys.modules,
        'vllm.compilation.breakable_cudagraph',
        NS(BreakableCUDAGraphCapture=NS(is_active=lambda: False)),
    )
    monkeypatch.setitem(
        sys.modules,
        'vllm.forward_context',
        NS(
            is_forward_context_available=lambda: True,
            get_forward_context=lambda: NS(cudagraph_runtime_mode=NS(name='PIECEWISE')),
        ),
    )
    assert bridge._piecewise_capture_group() == 1
    monkeypatch.setitem(
        sys.modules,
        'vllm.forward_context',
        NS(
            is_forward_context_available=lambda: True,
            get_forward_context=lambda: NS(cudagraph_runtime_mode=NS(name='FULL')),
        ),
    )
    assert bridge._piecewise_capture_group() == 0
