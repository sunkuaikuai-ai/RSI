#!/usr/bin/env python3
"""Single-HCU component verification. Run inside the prepared nmz10 container."""

import argparse
from contextlib import ExitStack, contextmanager
import os
from statistics import median
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
import torch.nn.functional as F


ROUTE_ROWS = (6, 12, 18, 24, 30, 36, 42, 48, 60, 72, 84, 96, 108, 120,
              144, 168, 192, 216, 240, 252)
BENCH_ROWS = (6, 12, 42, 48, 72, 252)


def capture(fn, stream):
    with torch.cuda.stream(stream):
        fn()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        result = fn()
    return graph, result


def micros(fn, iters):
    samples = []
    for _ in range(3):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000 / iters)
    return median(samples)


def report(label, base, candidate, base_graph, candidate_graph, iters):
    eager = micros(base, iters), micros(candidate, iters)
    graph = micros(base_graph.replay, iters), micros(candidate_graph.replay, iters)
    print(f"{label}: eager base/candidate={eager[0]:.2f}/{eager[1]:.2f} us "
          f"graph={graph[0]:.2f}/{graph[1]:.2f} us")


def check_route(actual, expected, padding, label):
    weights, ids = actual
    ref_w, ref_i = expected
    if weights.dtype != torch.float32 or ids.dtype != ref_i.dtype:
        raise AssertionError(f"{label}: output dtype {weights.dtype}/{ids.dtype}")
    torch.testing.assert_close(ids, ref_i, rtol=0, atol=0, msg=f"{label}: ids")
    torch.testing.assert_close(weights[~padding], ref_w[~padding], rtol=5e-5,
                               atol=2e-6, msg=f"{label}: active weights")
    torch.testing.assert_close(ids[padding], torch.full_like(ids[padding], -1))
    torch.testing.assert_close(weights[padding], torch.zeros_like(weights[padding]))


def golden_route(logits, bias, padding, scale, renormalize, dtype):
    scores = F.softplus(logits).sqrt()
    ids = (scores + bias).argsort(dim=-1, descending=True, stable=True)[:, :6]
    weights = scores.gather(1, ids)
    if renormalize:
        denom = weights.sum(dim=-1, keepdim=True)
        weights = weights / torch.where(denom > 0, denom, 1)
    return (weights.mul(scale).masked_fill(padding[:, None], 0),
            ids.to(dtype).masked_fill(padding[:, None], -1))


@contextmanager
def route_fixture():
    from vllm.config import CompilationConfig, VllmConfig, set_current_vllm_config
    from vllm.distributed import parallel_state
    from vllm.model_executor.layers.fused_moe.router.fused_topk_bias_router import (
        FusedTopKBiasRouter,
    )
    from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear
    from vllm.plugins import load_general_plugins
    from hcu_vllm_das.quantization.ct_w4a8_method import HcuCTW4A8MoEMethod
    from hcu_vllm_das.moe.router_stagger import bind_router

    load_general_plugins()
    vcfg = VllmConfig(compilation_config=CompilationConfig(mode=0, custom_ops=["all"]))
    cfg = NS(parallel_config=NS(tensor_parallel_size=1, prefill_context_parallel_size=1,
                               decode_context_parallel_size=1, use_ubatching=False,
                               enable_eplb=False, enable_elastic_ep=False),
             compilation_config=vcfg.compilation_config, lora_config=None,
             kv_transfer_config=NS(kv_role="kv_both", kv_connector="DecodeBenchConnector"))
    with ExitStack() as stack:
        stack.enter_context(patch.object(parallel_state, "_TP", NS(rank_in_group=0, world_size=1)))
        stack.enter_context(set_current_vllm_config(vcfg))
        gate = GateLinear(5120, 384, out_dtype=torch.float32,
                          params_dtype=torch.bfloat16).cuda()
        gate.weight.normal_(std=0.014)
        bias = torch.randn(384, device="cuda") * 0.1
        router = FusedTopKBiasRouter(
            top_k=6, global_num_experts=384, e_score_correction_bias=bias,
            renormalize=True, routed_scaling_factor=2.5, scoring_func="sqrtsoftplus",
        )
        method = object.__new__(HcuCTW4A8MoEMethod)
        runner = NS(gate=gate, router=router, _fse_fuse_gate=False,
                    routed_input_transform=None, do_naive_dispatch_combine=False,
                    routed_experts=NS(quant_method=method),
                    moe_config=NS(hidden_dim=5120, is_sequence_parallel=False,
                                  moe_parallel_config=NS(all2all_backend="deepep_low_latency")))
        layer = NS(gate=gate, experts=runner)
        if not bind_router(cfg, layer):
            raise RuntimeError("The production stagger binding could not be installed")
        yield cfg, layer


def test_route_variants(stream, iters):
    from lightop.moe import (
        moe_fused_gate_sqrtsoftplus_v41_hcu_deepep,
        moe_fused_gate_sqrtsoftplus_v41_hcu_fused,
    )

    m = 42
    logits = torch.randn(m, 384, device="cuda")
    bias = torch.randn(384, device="cuda") * 0.1
    rows = torch.arange(m, device="cuda")
    count = torch.tensor(m, device="cuda", dtype=torch.int32)
    for op, padding_id in ((moe_fused_gate_sqrtsoftplus_v41_hcu_fused, 0),
                           (moe_fused_gate_sqrtsoftplus_v41_hcu_deepep, -1)):
        for count_dtype in (torch.int32, torch.int64):
            count = count.to(count_dtype)
            def run():
                return op(logits, bias, 6, 0, True, 2.5, True, count)

            graph, output = capture(run, stream)
            for live in (0, 1, 21, 42):
                count.fill_(live)
                logits.normal_()
                graph.replay()
                padding = rows >= live
                ref_w, ref_i = golden_route(logits, bias, padding, 2.5, True, torch.int64)
                ref_i = ref_i.masked_fill(padding[:, None], padding_id)
                torch.testing.assert_close(output[1], ref_i, rtol=0, atol=0)
                torch.testing.assert_close(output[0], ref_w, rtol=5e-5, atol=2e-6)
            print(f"{op.__name__} {count_dtype}: graph {micros(graph.replay, iters):.2f} us")


def test_router(stream, iters):
    from vllm import envs
    from vllm.forward_context import override_forward_context
    from vllm.model_executor.layers.fused_moe.router.fused_topk_bias_router import fused_topk_bias
    from hcu_vllm_das.moe import decode_lightop_gate as gate_impl
    from hcu_vllm_das.moe.decode_lightop_gate import BUCKETS, SWITCH, bind_decode_gate
    from lightop.moe import bf16_mega_gate_hcu, moe_fused_gate_sqrtsoftplus_v41_hcu

    assert set(ROUTE_ROWS) == BUCKETS

    with ExitStack() as stack:
        stack.enter_context(patch.dict(os.environ, {"VLLM_HCU_USE_CUSTOM_OPS": "1",
                                                   "VLLM_MOE_SKIP_PADDING": "1"}))
        stack.enter_context(patch.object(envs, "VLLM_MOE_SKIP_PADDING", True))
        cfg, layer = stack.enter_context(route_fixture())
        gate, router = layer.gate, layer.experts.router
        native_project = gate.forward
        context = NS(is_padding=None)
        bias = router.e_score_correction_bias
        empty = torch.empty((0, 5120), device="cuda", dtype=torch.bfloat16)
        ids, weights = bf16_mega_gate_hcu(empty, gate.weight, 6, False, 0, 2.5, 0, bias=bias)
        assert ids.shape == weights.shape == (0, 6)
        weights, ids = moe_fused_gate_sqrtsoftplus_v41_hcu(
            empty.new_empty((0, 384), dtype=torch.float32), bias, 6)
        assert ids.shape == weights.shape == (0, 6)
        with patch.dict(os.environ, {SWITCH: "mega"}):
            for attr, value in (("_hash_indices_table", object()), ("bias_vl", bias),
                                ("eplb_state", object()), ("num_fused_shared_experts", 1)):
                with patch.object(router, attr, value):
                    assert not bind_decode_gate(cfg, layer), attr

        for m in (1, *ROUTE_ROWS, 253):
            x = torch.randn(m, 5120, device="cuda", dtype=torch.bfloat16)
            rows = torch.arange(m, device="cuda")
            padding = torch.zeros(m, dtype=torch.bool, device="cuda")
            context.is_padding = padding
            bias = router.e_score_correction_bias
            dtype = torch.int64 if m in (12, 48, 252) else torch.int32

            def base():
                logits, _ = native_project(x)
                return fused_topk_bias(
                    x, logits, "sqrtsoftplus", bias, 6, router.renormalize,
                    indices_type=dtype, routed_scaling_factor=router.routed_scaling_factor,
                )

            def run():
                logits, _ = gate(x)
                return router.select_experts(x, logits, dtype)

            with override_forward_context(context):
                base_graph, base_output = capture(base, stream)
                for mode in ("v41", "mega"):
                    with patch.dict(os.environ, {SWITCH: mode}):
                        if not bind_decode_gate(cfg, layer):
                            raise RuntimeError(f"Could not bind {mode}. Check installed LightOp/Core ABI.")
                    # The capture callback stays inside Core's select_experts.
                    seen = []
                    calls = []
                    binding = router._hcu_decode_lightop_gate
                    op = binding.operators[mode]

                    def witnessed(*args, **kwargs):
                        calls.append(1)
                        return op(*args, **kwargs)

                    router.set_capture_fn(lambda ids: seen.append(ids.dtype))
                    with patch.dict(binding.operators, {mode: witnessed}):
                        candidate_graph, output = capture(run, stream)
                    router.set_capture_fn(None)
                    assert seen == [dtype, dtype], (mode, m, seen)
                    assert len(calls) == (2 if m in ROUTE_ROWS else 0), (mode, m, calls)
                    for replay in range(3):
                        x.normal_()
                        if replay == 0:
                            padding.zero_()
                        elif replay == 1:
                            padding.copy_(rows % 4 == 1)  # includes interior holes
                        else:
                            padding.fill_(True)
                        base_graph.replay()
                        candidate_graph.replay()
                        # Both implementations must mark invalid IDs. The candidate
                        # also gives padding weights a defined, harmless zero value.
                        check_route(output, base_output, padding, f"{mode} M={m} replay={replay}")
                    padding.zero_()
                    x.zero_()
                    saved_bias = bias.clone()
                    bias.zero_()
                    base_graph.replay()
                    candidate_graph.replay()
                    ties = torch.arange(6, device="cuda", dtype=dtype).expand(m, 6)
                    torch.testing.assert_close(output[1], ties, rtol=0, atol=0)
                    check_route(output, base_output, padding, f"{mode} M={m} ties")
                    bias.copy_(saved_bias)
                    x.normal_()
                    if m in BENCH_ROWS:
                        report(f"gate {mode} M={m}", base, run, base_graph, candidate_graph, iters)
                print(f"gate M={m}: {'LightOp' if m in ROUTE_ROWS else 'native fallback'}, parity and replay")

        # Explicitly exercise rollback and the supported non-normalized scale.
        context.is_padding = torch.zeros(42, dtype=torch.bool, device="cuda")
        x = torch.randn(42, 5120, device="cuda", dtype=torch.bfloat16)
        router.renormalize = False
        with override_forward_context(context):
            for mode in ("v41", "mega", "0"):
                with patch.dict(os.environ, {SWITCH: mode}):
                    assert bind_decode_gate(cfg, layer) == (mode != "0")
                logits, _ = gate(x)
                actual = router.select_experts(x, logits, torch.int32)
                ref_logits, _ = native_project(x)
                expected = golden_route(ref_logits, bias, context.is_padding, 2.5, False, torch.int32)
                check_route(actual, expected, context.is_padding, f"normalization off, {mode}")
            assert gate.forward == native_project and not hasattr(router, "_hcu_decode_lightop_gate")
            with patch.dict(os.environ, {SWITCH: "mega"}):
                assert bind_decode_gate(cfg, layer)
            cold = torch.cuda.Stream()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=cold):
                logits, _ = gate(x)
                assert logits is not x, "a cold capture stream must use native projection"
                actual = router.select_experts(x, logits, torch.int32)
            graph.replay()
            check_route(actual, expected, context.is_padding, "cold capture fallback")
            with patch.dict(os.environ, {SWITCH: "armed"}):
                assert bind_decode_gate(cfg, layer)
            assert gate(x)[0] is not x

            def hot_mode(configured_mode):
                return "mega"

            def armed_run():
                logits, _ = gate(x)
                return router.select_experts(x, logits, torch.int32)

            # Simulate RSIPod's function-body edit on an existing binding.
            with patch.object(gate_impl._live_mode, "__code__", hot_mode.__code__):
                assert gate(x)[0] is x
                hot_graph, actual = capture(armed_run, stream)
            assert gate(x)[0] is not x
            hot_graph.replay()
            check_route(actual, expected, context.is_padding, "armed Python edit and recapture")

    test_route_variants(stream, iters)


def marlin_pack(nibbles):
    """LightOp's reference K32/N64 order, eight signed nibbles per INT32."""
    e, n, k = nibbles.shape
    order = (4, 0, 5, 1, 6, 2, 7, 3)
    indices = torch.tensor([
        ((lane // 16) * 8 + row) * 64 + (lane % 16) * 4 + col
        for lane in range(64) for col in range(4) for row in order
    ], device=nibbles.device)
    shifts = torch.arange(0, 32, 4, device=nibbles.device, dtype=torch.int32)
    packed = torch.empty((e, k // 32, 4 * n), device=nibbles.device, dtype=torch.int32)
    for source, dest in zip(nibbles, packed, strict=True):
        tiles = source.T.reshape(k // 32, 32, n // 64, 64).permute(0, 2, 1, 3)
        values = tiles.reshape(-1, 2048).index_select(1, indices)
        words = (values.reshape(-1, 8).to(torch.int32) << shifts).sum(dim=-1, dtype=torch.int32)
        dest.copy_(words.view_as(dest))
    return packed


def test_gemm(stream, iters, e, capacity):
    import deepgemm
    from lightop.gemm_ops import m_grouped_w4a8_gemm_nt_masked

    for label, n, k in (("W13", 4608, 5120), ("W2", 5120, 2304)):
        shape = (e, capacity, n)
        nib = torch.randint(0, 16, (e, n, k), device="cuda", dtype=torch.int8)
        raw = (nib[..., 0::2] << 4 | nib[..., 1::2]).contiguous()
        hipc_w = deepgemm.view_w4a8_moe_hipc_weight_n32_layout(
            deepgemm.pack_w4a8_moe_hipc_weight(raw))
        light_w = marlin_pack(nib)
        scale_storage = torch.empty(e * n + (2 * 1024 * 1024 // 4), device="cuda")
        b_scale = scale_storage[:e * n].view(e, n, 1).uniform_(0.0001, 0.001)
        a = torch.randint(-127, 128, (e, capacity, k), device="cuda", dtype=torch.int8)
        a_scale = torch.rand(e, capacity, 1, device="cuda").mul_(0.01).add_(0.001)
        counts = torch.zeros(e, device="cuda", dtype=torch.int32)
        ref = torch.empty(shape, device="cuda", dtype=torch.bfloat16)
        out = torch.empty_like(ref)

        def base():
            deepgemm.m_grouped_w4a8_gemm_nt_masked_hipc(
                (a, a_scale), (hipc_w, b_scale), ref, counts, capacity,
            )

        def candidate(hint=capacity):
            m_grouped_w4a8_gemm_nt_masked(
                (a, a_scale), (light_w, b_scale), out, counts, hint,
            )

        base_graph, _ = capture(base, stream)
        candidate_graph, _ = capture(candidate, stream)

        def replay(values, name, graph):
            counts.copy_(torch.tensor(values, dtype=torch.int32, device="cuda"))
            # A stale valid row from a previous replay must not pass parity.
            out.fill_(torch.nan)
            ref.fill_(torch.nan)
            base_graph.replay()
            graph.replay()
            active = torch.arange(capacity, device="cuda")[None, :] < counts[:, None]
            torch.testing.assert_close(out[active], ref[active], atol=1e-2, rtol=1e-2,
                                       msg=f"{label} {name} HIPC vs LightOp")
            for expert in {0, min(1, e - 1), e - 1}:
                size = values[expert]
                if not size:
                    continue
                picks = torch.tensor([0, size // 2, size - 1], device="cuda")
                signed = torch.where(nib[expert] < 8, nib[expert], nib[expert] - 16)
                gold = a[expert, picks].float() @ signed.float().T
                gold = (gold * a_scale[expert, picks] * (16 * b_scale[expert].T)).bfloat16()
                torch.testing.assert_close(out[expert, picks], gold, atol=1e-2, rtol=1e-2,
                                           msg=f"{label} {name} signed INT4 reference")

        replay([0] * e, "zero", candidate_graph)
        for m in BENCH_ROWS:
            mean = max(1, m * 8 * 6 // 384)
            # A given expert can receive at most one copy of each sender token.
            # Bind that worst case to this graph bucket without reading counts.
            hint = min(capacity, m * 8)

            def bucket_candidate():
                candidate(hint)

            bucket_graph, _ = capture(bucket_candidate, stream)
            a[0, 0].random_(-127, 128)
            replay([mean] * e, f"balanced M={m}", bucket_graph)
            report(f"{label} E={e} cap={capacity} balanced M={m} asm_hint={hint}",
                   base, bucket_candidate, base_graph, bucket_graph, iters)
            skew = [mean] * e
            skew[0] = min(capacity, m * 8)
            skew[-1] = 0
            replay(skew, f"skewed M={m}", bucket_graph)
            del bucket_graph
        for m in (1, 255, 256, 257, capacity):
            if m <= capacity:
                replay([m] + [0] * (e - 1), f"single active expert={m}", candidate_graph)
        print(f"{label}: isolated ASM vs HIPC graph replay parity")
        del base_graph, candidate_graph, a, a_scale, ref, out, nib, raw, hipc_w, light_w


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=("all", "router", "gemm"), default="all")
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--experts", type=int, default=48, help="local experts for GEMM")
    parser.add_argument("--capacity", type=int, default=2048, help="masked GEMM row extent")
    args = parser.parse_args()
    if args.iters < 1 or args.experts < 2 or args.capacity < 256 or args.capacity % 256:
        parser.error("require iters >= 1, experts >= 2 and capacity a multiple of 256")
    if not torch.version.hip or not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        parser.error("Expose one HCU to this process with HIP_VISIBLE_DEVICES")
    torch.cuda.set_device(0)
    torch.manual_seed(103)
    props = torch.cuda.get_device_properties(0)
    print(f"torch={torch.__version__} arch={props.gcnArchName} device={props.name}")
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        if args.part in ("all", "router"):
            test_router(stream, args.iters)
        if args.part in ("all", "gemm"):
            test_gemm(stream, args.iters, args.experts, args.capacity)
    torch.cuda.synchronize()
    print("TRA-103 component checks passed")


if __name__ == "__main__":
    main()
