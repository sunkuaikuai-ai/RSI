# SPDX-License-Identifier: Apache-2.0
"""Check changing draft inputs against the installed CT operators in HIP graphs."""
import pytest
import torch

pytestmark = [pytest.mark.hcu, pytest.mark.skipif(not torch.cuda.is_available(), reason="HCU required")]


@pytest.mark.parametrize("rows", [5, 6, 12, 18, 24, 30, 48])
@torch.inference_mode()
def test_draft_norm_and_routing_graph(rows):
    from hcu_adapter.kernels import draft_router_triton, rms_int8_cpp, router_stagger_triton
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.fused_moe.router.fused_topk_bias_router import fused_topk_bias

    torch.manual_seed(136 + rows)
    x = torch.randn(rows, 5120, device="cuda", dtype=torch.bfloat16)
    w = torch.randn_like(x[0])
    gate = torch.randn(128, 5120, device="cuda", dtype=torch.bfloat16) * .014
    bias = torch.randn(128, device="cuda") * .05
    norm = rms_int8_cpp.module().apply

    def fused():
        logits = router_stagger_triton.project(x, gate)
        return (*norm(x, w, 1e-6), *draft_router_triton.vllm_top3(logits, bias, torch.int32, 1.))

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        fused()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            y, codes, scales, weights, ids = fused()
        for magnitude in (.02, .2, 3.):
            x.normal_().mul_(magnitude)
            expected_y = torch.empty_like(x)
            ops.rms_norm(expected_y, x, w, 1e-6)
            expected_q, expected_s, _ = ops.scaled_int8_quant(expected_y, None, None, symmetric=True)
            logits = torch.mm(x, gate.T, out_dtype=torch.float32)
            expected_w, expected_i = fused_topk_bias(x, logits, "sqrtsoftplus", bias, 3, True)
            before = torch.cuda.memory_stats()['allocation.all.allocated']
            graph.replay()
            stream.synchronize()
            assert before == torch.cuda.memory_stats()['allocation.all.allocated']
            assert torch.equal(y, expected_y) and torch.equal(codes, expected_q)
            assert torch.equal(scales, expected_s) and torch.equal(ids, expected_i)
            torch.testing.assert_close(weights, expected_w, rtol=3e-5, atol=1e-6)


@torch.inference_mode()
def test_draft_top3_padding_and_vision_bias():
    from hcu_adapter.kernels.draft_router_triton import vllm_top3
    from vllm import _custom_ops as ops

    logits = torch.linspace(-2, 2, 128, device="cuda").repeat(6, 1)
    bias = torch.zeros_like(logits[0])
    vl = logits[0].flip([0]).contiguous()
    tokens = torch.tensor([99, 100, 101, 104, 105, 106], device="cuda")
    padding = torch.tensor([0, 0, 0, 0, 0, 1], dtype=torch.bool, device="cuda")
    weights = torch.empty(6, 3, device="cuda")
    ids = torch.empty_like(weights, dtype=torch.int32)
    ops.topk_hash_softplus_sqrt(weights, ids, torch.empty_like(ids), logits, True, 1.,
                               bias, tokens, None, padding, vl, 100)
    actual, idx = vllm_top3(logits, bias, torch.int32, 1., padding, tokens, vl, 100)
    assert torch.equal(idx, ids)
    torch.testing.assert_close(actual, weights, rtol=1e-6, atol=1e-7)


@torch.inference_mode()
def test_draft_top3_native_ties_and_fallback():
    from hcu_adapter.kernels.draft_router_triton import vllm_top3
    from vllm import _custom_ops as ops

    logits = torch.zeros(6, 128, device="cuda")
    logits[1::2, 7::8] = 1
    bias = torch.zeros_like(logits[0])
    weights = torch.empty(6, 3, device="cuda")
    ids = torch.empty_like(weights, dtype=torch.int32)
    ops.topk_hash_softplus_sqrt(weights, ids, torch.empty_like(ids), logits, True, .5,
                               bias, None, None, None, None, 0)
    got, idx = vllm_top3(logits, bias, torch.int64, .5)
    assert torch.equal(idx, ids)
    torch.testing.assert_close(got, weights, rtol=1e-6, atol=1e-7)
    assert vllm_top3(logits, bias, torch.int16, .5) is None
    assert vllm_top3(logits.bfloat16(), bias, torch.int32, 1.) is None
    assert vllm_top3(logits, bias, torch.int32, 1., tokens=None, vl_bias=bias, sentinel=100) is None


@torch.inference_mode()
def test_owned_router_calls_top3_and_preserves_native_fallback(monkeypatch):
    from types import SimpleNamespace
    from hcu_vllm_das.moe import router_stagger
    from hcu_adapter.kernels import draft_router_triton
    from vllm.model_executor.layers.fused_moe.router.fused_topk_bias_router import FusedTopKBiasRouter

    bias = torch.randn(128, device="cuda") * .01
    router = FusedTopKBiasRouter(3, 128, bias, scoring_func="sqrtsoftplus")
    original = router._compute_routing
    moe = SimpleNamespace(experts=SimpleNamespace(router=router))
    monkeypatch.setattr(router_stagger, "bind_router", lambda config, moe: True)
    logits = torch.randn(6, 128, device="cuda")
    tokens = torch.arange(6, device="cuda")
    expected_w, expected_i = original(logits, logits, torch.int32)
    calls = []
    fast = draft_router_triton.vllm_top3

    def select(*args):
        result = fast(*args)
        calls.append(result is not None)
        return result

    monkeypatch.setattr(draft_router_triton, "vllm_top3", select)
    assert router_stagger.bind_draft_router(None, moe)
    actual_w, actual_i = router._compute_routing(logits, logits, torch.int32)
    assert calls == [True] and torch.equal(actual_i, expected_i)
    torch.testing.assert_close(actual_w, expected_w, rtol=1e-6, atol=1e-7)

    router._hash_indices_table = torch.arange(18, device="cuda", dtype=torch.int64).view(6, 3)
    got = router._compute_routing(logits, logits, torch.int32, input_ids=tokens)
    ref = original(logits, logits, torch.int32, input_ids=tokens)
    assert calls == [True]
    assert all(torch.equal(a,b) for a,b in zip(got,ref))

    router._hash_indices_table = None
    router.num_fused_shared_experts = 1
    got = router._compute_routing(logits, logits, torch.int32)
    ref = original(logits, logits, torch.int32)
    assert calls == [True]
    assert all(torch.equal(a,b) for a,b in zip(got,ref))


@torch.inference_mode()
def test_existing_sglang_draft_top3_semantics():
    from hcu_adapter.kernels.draft_router_triton import sqrtsoftplus_topk

    logits = torch.zeros(3, 128, device="cuda")
    logits[1, 9] = float("nan")
    logits[2, 17] = 1
    bias = torch.zeros_like(logits[0])
    weights, ids = sqrtsoftplus_topk(logits, bias, 3, 1.)
    assert ids.tolist() == [[0,1,2],[9,0,1],[17,0,1]]
    torch.testing.assert_close(weights[0], torch.full_like(weights[0], 1/3))
