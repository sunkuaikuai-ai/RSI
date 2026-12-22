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
