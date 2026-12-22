# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='requires HIP')


@pytest.mark.parametrize('rows', [12, 18, 24, 30, 48])
@pytest.mark.parametrize('dtype', [torch.int64, torch.int32])
@torch.inference_mode()
def test_uniform_target_routing_and_rng(monkeypatch, rows, dtype):
    from vllm import envs
    from vllm.model_executor.layers.fused_moe.router.routing_simulator_router import RoutingSimulatorRouter
    from hcu_vllm_das.moe.uniform_router import bind_uniform_router
    from hcu_adapter.kernels import uniform_router_triton as kernel

    monkeypatch.setattr(envs, 'VLLM_MOE_ROUTING_SIMULATION_STRATEGY', 'uniform_random')
    router = RoutingSimulatorRouter(6, 384, None)
    original = router._compute_routing
    assert bind_uniform_router(router)
    x = torch.zeros(rows, 384, device='cuda')
    with torch.random.fork_rng(devices=[x.device]):
        torch.cuda.manual_seed(136)
        expected = original(x, x, dtype)
        rng = torch.cuda.get_rng_state()
        torch.cuda.manual_seed(136)
        got = router._compute_routing(x, x, dtype)
        assert torch.equal(rng, torch.cuda.get_rng_state())
        for value, ref in zip(got, expected, strict=True):
            assert value.dtype == ref.dtype and torch.equal(value, ref)

    # Reuse the same native gather for ties. Its choice at the cutoff can be
    # nondeterministic. Sort order after a given gather is deterministic.
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        values = torch.empty(rows, 6, device='cuda')
        ids = torch.arange(rows * 6, device='cuda').view(rows, 6)
        kernel.finish(values, ids, dtype)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            weights, actual_ids = kernel.finish(values, ids, dtype)
        for levels in (1, 2, 4, 6):
            values.random_(levels)
            ref = ids.gather(1, values.sort(dim=-1, descending=True).indices)
            before = torch.cuda.memory_stats()['allocation.all.allocated']
            graph.replay()
            stream.synchronize()
            assert torch.cuda.memory_stats()['allocation.all.allocated'] == before
            assert torch.equal(actual_ids, ref) and bool(weights.eq(1).all())

    def unexpected(*args, **kwargs):
        pytest.fail('unsupported calls must use the native strategy')

    monkeypatch.setattr(kernel, 'finish', unexpected)
    short = x[:1]
    weights, _ = router._compute_routing(short, short, dtype)
    assert weights.shape == (1, 6)
    monkeypatch.setattr(envs, 'VLLM_MOE_ROUTING_SIMULATION_STRATEGY', 'normal_routing')
    assert not bind_uniform_router(RoutingSimulatorRouter(6, 384, None))
