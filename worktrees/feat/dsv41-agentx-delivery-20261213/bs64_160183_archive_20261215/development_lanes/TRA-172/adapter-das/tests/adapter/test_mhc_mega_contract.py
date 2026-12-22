# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""CPU policy/cache tests only; GPU numerical acceptance is a separate probe."""
from types import SimpleNamespace
import gc

import pytest
import torch

from hcu_adapter.kernels.mhc_mega import MhcMegaProvider, MhcMegaRuntime


def test_provider_detects_rebinding():
    function = lambda: None
    owner = SimpleNamespace(mega_mhc=function)
    provider = MhcMegaProvider(((owner, 'mega_mhc', function),), function,
                               function, 'digest', 'test')
    provider.require_healthy()
    owner.mega_mhc = lambda: None
    with pytest.raises(RuntimeError, match='provider changed'):
        provider.require_healthy()


def _runtime(monkeypatch):
    calls = []
    def prepare(fn):
        calls.append(fn.shape)
        return fn.clone()
    runtime = MhcMegaRuntime(SimpleNamespace(prepare=prepare), None)
    # Only cache bookkeeping is under test, never pretend these are GPU events.
    monkeypatch.setattr(runtime, '_record', lambda value, stream: (value, None, 0))
    monkeypatch.setattr(runtime, '_ready', lambda entry, stream: entry[0])
    return runtime, calls


def test_prepack_cache_invalidates_on_in_place_weight_update(monkeypatch):
    runtime, calls = _runtime(monkeypatch)
    fn = torch.zeros(24, 16)
    first = runtime._prepare(fn, None)
    assert runtime._prepare(fn, None) is first and len(calls) == 1
    fn.add_(1)
    second = runtime._prepare(fn, None)
    assert second is not first and torch.equal(second, fn) and len(calls) == 2
    assert not torch.equal(first, fn)
    stats = runtime.cache_stats()
    assert (stats['repack'], stats['reuse'], stats['calls'], stats['versionless']) == (2, 1, 3, 0)
    del fn
    gc.collect()
    assert not runtime._packed


def test_versionless_inference_weights_are_not_cached(monkeypatch):
    runtime, calls = _runtime(monkeypatch)
    with torch.inference_mode():
        fn = torch.zeros(24, 16)
        runtime._prepare(fn, None)
        fn.add_(1)
        second = runtime._prepare(fn, None)
        assert torch.equal(second, fn)
    assert len(calls) == 2 and not runtime._packed
    stats = runtime.cache_stats()
    assert (stats['repack'], stats['reuse'], stats['versionless']) == (2, 0, 2)


def test_versionless_warning_and_warmup_summary_are_logged_once(monkeypatch, caplog):
    runtime, calls = _runtime(monkeypatch)
    caplog.set_level('DEBUG', logger='hcu.adapter')
    with torch.inference_mode():
        fn = torch.zeros(24, 16)
        for _ in range(130):
            runtime._prepare(fn, None)
    stats = runtime.cache_stats()
    assert (stats['repack'], stats['reuse'], stats['calls']) == (130, 0, 130)
    messages = [record.getMessage() for record in caplog.records]
    assert sum('no mutation version' in text for text in messages) == 1
    assert sum('after warmup' in text for text in messages) == 1
    assert any('repack=128 reuse=0 versionless=128 calls=128' in text for text in messages)


def test_y_scratch_reuses_shape_but_separates_shapes_and_streams(monkeypatch):
    runtime, _ = _runtime(monkeypatch)
    r = torch.empty(2, 4, 8, dtype=torch.bfloat16)
    stream = SimpleNamespace(cuda_stream=0)
    first = runtime._y_scratch(r, stream)
    assert runtime._y_scratch(r, stream) is first
    assert runtime._y_scratch(torch.empty_like(r), stream) is first
    other_tokens = runtime._y_scratch(torch.empty(3, 4, 8, dtype=r.dtype), stream)
    other_hidden = runtime._y_scratch(torch.empty(2, 4, 16, dtype=r.dtype), stream)
    other_stream = runtime._y_scratch(r, SimpleNamespace(cuda_stream=1))
    assert other_tokens.shape == (3, 8) and other_hidden.shape == (2, 16)
    assert len({t.data_ptr() for t in (first, other_tokens, other_hidden, other_stream)}) == 4
    assert (r.device, 2, 8) in runtime._scratch
    assert runtime.cache_stats()['scratch_allocations'] == 4
    assert runtime.cache_stats()['scratch_reuses'] == 2


def test_eager_y_scratch_bounds_variable_rows_and_isolates_streams(monkeypatch):
    runtime, _ = _runtime(monkeypatch)
    stream = SimpleNamespace(cuda_stream=0)
    other = SimpleNamespace(cuda_stream=1)
    residual = torch.empty(4096, 4, 8, dtype=torch.bfloat16)
    largest = runtime._eager_y_scratch(residual, stream)
    for rows in range(1, 4097, 13):
        view = runtime._eager_y_scratch(residual[:rows], stream)
        assert view.shape == (rows, 8) and view.is_contiguous()
        assert view.data_ptr() == largest.data_ptr()
    assert runtime._eager_y_scratch(residual, stream) is largest
    concurrent = runtime._eager_y_scratch(residual, other)
    expanded = runtime._eager_y_scratch(torch.empty(4100, 4, 8, dtype=residual.dtype), stream)
    assert len({largest.data_ptr(), concurrent.data_ptr(), expanded.data_ptr()}) == 3
    assert runtime._eager_y_scratch(residual, other) is concurrent
    assert len(runtime._eager_scratch) == 2
    assert not runtime._scratch
    assert runtime.cache_stats()['scratch_allocations'] == 3


def test_cpu_or_unsupported_seams_never_enter_mega():
    residual = torch.zeros(2, 4, 5120, dtype=torch.bfloat16)
    fn = torch.zeros(24, 20480)
    scale, base = torch.ones(3), torch.zeros(24)
    prev, x = torch.ones(2, 4), torch.zeros(2, 5120, dtype=torch.bfloat16)
    post, comb = torch.ones(2, 4, 1), torch.ones(2, 4, 4)
    arguments = (residual, fn, scale, base, prev, None, None, x, post, comb, 20)
    assert not MhcMegaRuntime.supported(*arguments)
    args = list(arguments); args[4] = None
    assert not MhcMegaRuntime.supported(*args)
    args = list(arguments); args[5] = x
    assert not MhcMegaRuntime.supported(*args)
    args = list(arguments); args[6] = torch.ones(5120)
    assert not MhcMegaRuntime.supported(*args)


def test_meta_outputs_preserve_contract_and_own_storage():
    residual = torch.empty(0, 4, 5120, device='meta', dtype=torch.bfloat16)
    result = MhcMegaRuntime.seam_meta(residual, None, None, None,
        1e-6, 1e-6, 1e-6, 2.0, 20, None, None, None, None)
    assert [tuple(t.shape) for t in result] == [
        (0, 4, 5120), (0, 4, 1), (0, 4, 4), (0, 5120), (0, 4)]
    assert [t.dtype for t in result] == [torch.bfloat16, torch.float32,
        torch.float32, torch.bfloat16, torch.float32]
    assert result[0] is not residual


def test_registered_mega_schema_and_fake_tensor(monkeypatch):
    from typing import get_type_hints

    from torch._library.infer_schema import infer_schema
    from torch._subclasses.fake_tensor import FakeTensorMode
    from hcu_adapter.bridges import vllm_mhc

    monkeypatch.setattr(vllm_mhc, 'torch', torch, raising=False)
    runtime = MhcMegaRuntime(None, None)
    seam, fake = vllm_mhc._declare_mega(runtime)
    name = 'mega_seam'
    library = torch.library.Library('mhc_mega_contract', 'FRAGMENT')
    # Torch 2.4 CPU uses evaluated annotations for schema inference.
    seam.__annotations__ = get_type_hints(seam)
    library.define(name + infer_schema(seam, mutates_args=[]))
    library.impl(name, seam, 'CPU')
    library._register_fake(name, fake)
    with FakeTensorMode():
        residual = torch.empty(2, 4, 16, dtype=torch.bfloat16)
        fn, scale, base = torch.empty(24, 64), torch.empty(3), torch.empty(24)
        pre = torch.empty(2, 4)
        x = torch.empty(2, 16, dtype=residual.dtype)
        post, comb = torch.empty(2, 4, 1), torch.empty(2, 4, 4)
        result = torch.ops.mhc_mega_contract.mega_seam(
            residual, fn, scale, base, 1e-6, 1e-6, 1e-6, 2.0, 20, pre, x, post, comb)
    assert [(t.shape, t.dtype) for t in result] == [
        ((2, 4, 16), torch.bfloat16), ((2, 4, 1), torch.float32),
        ((2, 4, 4), torch.float32), ((2, 16), torch.bfloat16), ((2, 4), torch.float32),
    ]


@pytest.mark.parametrize("capturing", [False, True])
def test_y_scratch_queries_capture_state_on_residual_device(monkeypatch, capturing):
    from contextlib import contextmanager

    runtime = MhcMegaRuntime(None, None)
    device_stack = [0]
    queried_devices = []

    @contextmanager
    def switch_device(dev):
        device_stack.append(torch.device(dev).index)
        try:
            yield
        finally:
            device_stack.pop()

    def is_capturing():
        queried_devices.append(device_stack[-1])
        return capturing

    monkeypatch.setattr(torch.cuda, "device", switch_device)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", is_capturing)

    residual = SimpleNamespace(
        is_cuda=True,
        device=torch.device("cuda", 2),
        dtype=torch.bfloat16,
        shape=(4, 4, 16),
        new_empty=lambda shape: torch.empty(shape, dtype=torch.bfloat16),
    )
    stream = SimpleNamespace(cuda_stream=99)
    out = runtime._y_scratch(residual, stream)
    assert out.shape == (4, 16)
    assert queried_devices == [2]
    assert device_stack == [0]
    if capturing:
        assert not runtime._eager_scratch
        assert len(runtime._scratch) == 1
    else:
        assert len(runtime._eager_scratch) == 1
        assert not runtime._scratch


def test_eager_y_scratch_resize_is_thread_safe_and_monotonic():
    import threading
    import time

    runtime = MhcMegaRuntime(None, None)
    key = (torch.device("cpu"), torch.bfloat16, 16, 7)
    sizes = [64, 512, 16, 256]
    barrier = threading.Barrier(len(sizes))
    results = [None] * len(sizes)
    errors = []

    def allocate(tokens, shape):
        if tokens < 512:
            time.sleep(0.015)
        return torch.empty(shape, dtype=torch.bfloat16)

    def worker(idx, tokens):
        try:
            residual = SimpleNamespace(
                device=torch.device("cpu"),
                dtype=torch.bfloat16,
                shape=(tokens, 4, 16),
                new_empty=lambda shape, t=tokens: allocate(t, shape),
            )
            stream = SimpleNamespace(cuda_stream=7)
            barrier.wait()
            results[idx] = runtime._eager_y_scratch(residual, stream)
        except BaseException as exc:  # pragma: no cover - surfaced below
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i, sz)) for i, sz in enumerate(sizes)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5)
    assert not errors
    for out, sz in zip(results, sizes):
        assert out.shape == (sz, 16)
    assert runtime._eager_scratch[key].shape == (512, 16)
