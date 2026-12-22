# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Dispatcher discovery and projection preflight, with no GPU work."""
from contextlib import nullcontext
from threading import local
from types import SimpleNamespace as NS

import pytest
import torch

from hcu_adapter.kernels import dsv41_int8_cpp as hip


def test_missing_wheel_and_link_failure_are_optional(monkeypatch, caplog):
    monkeypatch.setattr(torch.version, 'hip', 'test-double')
    for path in (None, '/missing/dsv41_int8_ops.so'):
        hip._native_ops.cache_clear()
        monkeypatch.setattr(hip, '_packaged_library', lambda: path)
        calls = []

        def fail(name):
            calls.append(name)
            raise OSError('missing HIP library')

        monkeypatch.setattr(torch.ops, 'load_library', fail)
        assert hip._native_ops() is None
        assert hip._native_ops() is None
        assert calls == ([] if path is None else [path])
    hip._native_ops.cache_clear()
    assert 'missing HIP library' in caplog.text


def test_projection_preflight_warm_capture_and_failure(monkeypatch):
    class Tensor:
        def __init__(self, shape, dtype, device):
            self.shape, self.dtype, self.device = shape, dtype, device
            self.ndim = len(shape)
            self.is_cuda = True

        def is_contiguous(self):
            return True

        def is_neg(self):
            return False

        def contiguous(self):
            return self

        def new_empty(self, shape):
            return Tensor(shape, self.dtype, self.device)

    monkeypatch.setattr(hip, '_supported_device', lambda _: True)
    monkeypatch.setattr(hip, '_WARMED', local())
    capture = True
    monkeypatch.setattr(hip, 'torch', NS(
        compiler=NS(is_compiling=lambda: False), version=NS(hip='test-double'),
        cuda=NS(device=lambda _: nullcontext(), is_current_stream_capturing=lambda: capture),
        Tensor=Tensor, bfloat16=torch.bfloat16, float16=torch.float16, float32=torch.float32,
        int8=torch.int8, int32=torch.int32, empty=Tensor,
        empty_like=lambda x, dtype: Tensor(x.shape, dtype, x.device),
    ))
    calls = []

    def quantize(x, codes, scales):
        assert x.is_contiguous() and codes.dtype is torch.int8
        assert scales.shape == (3, 8, 1) and scales.dtype is torch.float32
        calls.append('quantize')

    def gemm(codes, weight, acc, groups, tile_n, group_major, algo_rank):
        assert acc.shape == (3, 8, 1024) and acc.dtype is torch.int32
        assert (groups, tile_n, group_major, algo_rank) == (8, 0, False, 0)
        calls.append('gemm')

    def scale(acc, xs, ws, out, groups, group_major):
        assert out.shape == acc.shape and out.dtype is torch.bfloat16
        assert (groups, group_major) == (8, False)
        calls.append('scale')

    monkeypatch.setattr(hip, '_native_ops', lambda: (quantize, gemm, scale))
    x = Tensor((3, 8, 4096), dtype=torch.bfloat16, device='cuda:0')
    w = Tensor((8192, 4096), dtype=torch.int8, device=x.device)
    s = Tensor((8192, 1), dtype=torch.float32, device=x.device)
    assert hip.try_projection(x, w, s) is None  # Unseen capture shape.
    capture = False
    assert hip.try_projection(x, w, Tensor(s.shape, torch.float16, s.device)) is None
    assert hip.try_projection(x, Tensor(w.shape, torch.float32, w.device), s) is None
    assert calls == []
    assert hip.try_projection(x, w, s).shape == (3, 8, 1024)
    capture = True
    assert hip.try_projection(x, w, s).shape == (3, 8, 1024)
    assert calls == ['quantize', 'gemm', 'scale'] * 2
    capture = False

    def failed_launch(*args):
        raise RuntimeError('launch failed')

    monkeypatch.setattr(hip, '_native_ops', lambda: (quantize, failed_launch, scale))
    with pytest.raises(RuntimeError, match='launch failed'):
        hip.try_projection(x, w, s)
    assert calls[-1] == 'quantize'
