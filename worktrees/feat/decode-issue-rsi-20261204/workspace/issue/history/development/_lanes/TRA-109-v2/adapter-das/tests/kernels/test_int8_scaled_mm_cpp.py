# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Vendor algorithm changes preserve integer math, tails, and graph input ownership."""
import subprocess
import sys

import pytest
import torch

pytestmark=pytest.mark.skipif(
    not torch.cuda.is_available()
    or getattr(torch.cuda.get_device_properties(0),'gcnArchName','').split(':')[0]!='gfx938',
    reason='requires installed gfx938 hipBLASLt INT8 provider',
)


def _inputs(m,n,k):
    a=torch.randint(-8,9,(m,k),device='cuda',dtype=torch.int8)
    w=torch.randint(-8,9,(n,k),device='cuda',dtype=torch.int8)
    sa=2.**torch.randint(-12,-4,(m,1),device='cuda',dtype=torch.float32)
    sw=2.**torch.randint(-12,-4,(n,1),device='cuda',dtype=torch.float32)
    return a,w,sa,sw


def _independent(actual,a,w,sa,sw):
    expected=((a.cpu().int()@w.cpu().int().t()).float()*sa.cpu())*sw.cpu().t()
    torch.testing.assert_close(actual.cpu(),expected.bfloat16(),rtol=0,atol=0)


def _capture_scaled_mm(stream, a, w, sa, sw):
    from hcu_adapter.kernels.int8_scaled_mm_cpp import try_scaled_mm
    # The adapter rebinds the linear module's alias. Warm the original kernel
    # directly so fallback setup cannot admit streams to the vendor cache.
    from vllm.model_executor.layers.quantization.compressed_tensors.triton_scaled_mm import (
        triton_scaled_mm,
    )

    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        triton_scaled_mm(a, w.t(), sa, sw, torch.bfloat16)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        assert try_scaled_mm(a, w, sa, sw) is None
        output = triton_scaled_mm(a, w.t(), sa, sw, torch.bfloat16)
    return graph, output


def _run_with_fresh_stream_cache(check):
    subprocess.run(
        [sys.executable, '-c',
         'import runpy, sys; runpy.run_path(sys.argv[1])[sys.argv[2]]()',
         __file__, check.__name__],
        check=True, timeout=180,
    )


@torch.inference_mode()
def test_continuous_rows_and_odd_matrix_tails():
    from hcu_adapter.kernels.int8_scaled_mm_cpp import try_scaled_mm
    torch.set_num_threads(2)
    torch.manual_seed(52)
    for m in range(1,258):
        args=_inputs(m,16*(m%7+1)+1,16*(m%9+1)+3)
        out=try_scaled_mm(*args)
        assert out is not None
        _independent(out,*args)


@pytest.mark.parametrize('m,n,k',[(7,192,256),(65,1024,512),(129,3073,513),(513,257,131)])
@torch.inference_mode()
def test_graph_replay_reads_changed_inputs(m,n,k,monkeypatch):
    from vllm.model_executor.kernels.linear.scaled_mm import triton

    def rebound_alias(*args, **kwargs):
        pytest.fail('graph fallback must bypass the bridge alias')

    monkeypatch.setattr(triton, 'triton_scaled_mm', rebound_alias)
    a,w,sa,sw=_inputs(m,n,k)
    graph,out=_capture_scaled_mm(torch.cuda.Stream(),a,w,sa,sw)
    for _ in range(2):
        a.random_(-8,9);w.random_(-8,9);sa.mul_(.5);sw.mul_(2.)
        graph.replay()
        _independent(out,a,w,sa,sw)


def test_two_graphs_captured_on_one_stream_can_replay_on_two_streams():
    _run_with_fresh_stream_cache(_check_concurrent_graph_replays)


@torch.inference_mode()
def _check_concurrent_graph_replays():
    from hcu_adapter.kernels.int8_scaled_mm_cpp import try_scaled_mm

    inputs = [_inputs(29, 160, 240), _inputs(43, 128, 256)]
    capture_stream = torch.cuda.Stream()
    capture_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(capture_stream):
        for args in inputs:
            assert try_scaled_mm(*args) is not None
    captures = [_capture_scaled_mm(capture_stream, *args) for args in inputs]
    replay_streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    for stream in replay_streams:
        stream.wait_stream(capture_stream)
    for _ in range(4):
        for (graph, _), stream in zip(captures, replay_streams):
            with torch.cuda.stream(stream):
                graph.replay()
    for stream in replay_streams:
        torch.cuda.current_stream().wait_stream(stream)
    for (_, output), args in zip(captures, inputs):
        _independent(output, *args)


def test_different_shapes_on_concurrent_streams():
    _run_with_fresh_stream_cache(_check_concurrent_eager_streams)


@torch.inference_mode()
def _check_concurrent_eager_streams():
    from hcu_adapter.kernels.int8_scaled_mm_cpp import try_scaled_mm

    inputs = [_inputs(71, 192, 256), _inputs(93, 128, 512)]
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    for args, stream in zip(inputs, streams):
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            assert try_scaled_mm(*args) is not None
    results = []
    for _ in range(4):
        for args, stream in zip(inputs, streams):
            with torch.cuda.stream(stream):
                results.append((try_scaled_mm(*args), args))
    for stream in streams:
        torch.cuda.current_stream().wait_stream(stream)
    for out, args in results:
        _independent(out, *args)


def test_explicit_stream_cache_is_bounded_and_keeps_default_stream_available():
    _run_with_fresh_stream_cache(_check_stream_cache_bound)


@torch.inference_mode()
def _check_stream_cache_bound():
    from hcu_adapter.kernels.int8_scaled_mm_cpp import try_scaled_mm

    args = _inputs(29, 160, 240)
    caller_stream = torch.cuda.current_stream()
    streams = [torch.cuda.Stream() for _ in range(6)]
    for index, stream in enumerate(streams):
        stream.wait_stream(caller_stream)
        with torch.cuda.stream(stream):
            output = try_scaled_mm(*args)
            assert (output is not None) == (index < 4)
        stream.synchronize()
    with torch.cuda.stream(streams[0]):
        assert try_scaled_mm(*args) is not None
    streams[0].synchronize()
    _independent(try_scaled_mm(*args), *args)


@pytest.mark.parametrize('m,n,k',[(6,32768,1280),(1,129280,5120),(42,5120,8192)])
@torch.inference_mode()
def test_projection_and_lm_head_match_current_provider_exactly(m,n,k):
    from hcu_adapter.kernels.int8_scaled_mm_cpp import try_scaled_mm
    from lightop.gemm_ops import hipblaslt_w8a8_channelwise_gemm
    torch.manual_seed(91)
    a=torch.randint(-127,128,(m,k),device='cuda',dtype=torch.int8)
    w=torch.randint(-127,128,(n,k),device='cuda',dtype=torch.int8)
    sa=torch.rand(m,1,device='cuda')*.003
    sw=torch.rand(n,1,device='cuda')*.003
    ok,reference=hipblaslt_w8a8_channelwise_gemm(a,w,sa,sw,m,n,k,'NT',torch.bfloat16,None)
    assert ok
    actual=try_scaled_mm(a,w,sa,sw,tune=True)
    assert actual is not None
    torch.testing.assert_close(actual,reference.view(m,n),rtol=0,atol=0)


@pytest.mark.parametrize('m', [112, 128])
@pytest.mark.parametrize('k', [3072, 6144, 8192, 12288])
@torch.inference_mode()
def test_former_legacy_failures_write_correct_results_and_replay(m, k):
    """Previously blacklisted geometries need an independent numerical oracle."""
    from hcu_adapter.kernels.int8_scaled_mm_cpp import try_scaled_mm
    torch.set_num_threads(2)
    torch.manual_seed(m + k)
    a, w, sa, sw = _inputs(m, 6144, k)
    columns = [0, 3071, 6143]
    actual = try_scaled_mm(a, w, sa, sw)
    assert actual is not None
    _independent(actual[:, columns], a, w[columns], sa, sw[columns])
    graph, replayed = _capture_scaled_mm(torch.cuda.Stream(), a, w, sa, sw)
    a.random_(-8, 9)
    w.random_(-8, 9)
    sa.mul_(.5)
    graph.replay()
    _independent(replayed[:, columns], a, w[columns], sa, sw[columns])


@torch.inference_mode()
def test_offline_plan_reloads_and_unknown_names_fall_back(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from hcu_adapter.kernels.int8_scaled_mm_cpp import try_scaled_mm, _library
    args = _inputs(19, 192, 256)
    lib = _library()
    assert lib is not None
    monkeypatch.setattr(lib, 'plan_root', tmp_path)

    # Descriptors live per host thread. A new thread models a fresh process's
    # cold descriptor cache without serializing any vendor algorithm object.
    def fresh(tune=False):
        with ThreadPoolExecutor(max_workers=1) as executor:
            return executor.submit(try_scaled_mm, *args, tune=tune).result()

    _independent(fresh(tune=True), *args)
    plans = list(tmp_path.glob('*/*.plan'))
    assert len(plans) == 1
    saved = plans[0].read_text()
    assert saved.strip()
    _independent(fresh(), *args)
    assert plans[0].read_text() == saved
    plans[0].write_text('unknown solution name\n')
    _independent(fresh(), *args)
    assert plans[0].read_text() == 'unknown solution name\n'
