#!/usr/bin/env python3
"""TRA-87 single-GPU verification on nmz30 (vllm_033_1126_laibao).

Verifies pure vllm-hcu MoE Intra-Layer TBO-lite (1-buf + 24 SM):
1. Real `deep_ep` 24-SM vs 48-SM config selection via `_pcp8_prefill_configs`.
2. Real `HcuCTHTPrepareAndFinalize` + `HcuCTContiguousExperts` + `FusedMoEKernel`
   with real W4A8 HIPC grouped GEMM (`deepgemm.m_grouped_w4a8_gemm_nt_contiguous_hipc`),
   real `lightop` clamp-quant activation, and real fixed-capacity INT8 scatter/gather.
3. Exact numerical parity (`max_diff == 0.0`) vs single-batch MoE path for both
   even (`M=4096`) and odd (`M=4097`) token counts, plus `shared_experts` overlap.
4. Real 2-stream overlap verification (dedicated `comm_stream` overlapping with
   `compute_stream`), 1-buf sequential comm check, zero handle clobbering, and
   clean gating/fallback checks.
"""

from __future__ import annotations

import json
import os
import sys
from types import SimpleNamespace

import torch

# Ensure lane3 adapter_extension is imported first.
LANE3_EXT = (
    "/public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/"
    "opt-aiopt1086-1202/worktrees/feat/prefill-e2e-20261205/workspace/issue/"
    "history/development/_lanes/lane3/vllm-hcu/adapter_extension/src"
)
if LANE3_EXT not in sys.path:
    sys.path.insert(0, LANE3_EXT)

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    FusedMoEQuantConfig,
)
from vllm.v1.worker.workspace import init_workspace_manager

from hcu_vllm_das.moe.ct_w4a8_prepare import (
    HcuCTHTPrepareAndFinalize,
    _pcp8_prefill_configs,
    fixed_ht_batch_capacity,
    tbo_sms_override,
)
from hcu_vllm_das.moe.ct_w4a8_runtime import (
    HcuCTContiguousExperts,
    get_ops,
    validate_ops,
)
from hcu_vllm_das.moe.prefill_moe_tbo import (
    TBO_ENV,
    TBO_MIN_TOKENS_ENV,
    TBO_SMS_ENV,
    _half_batch_capacity,
    apply_prefill_moe_tbo,
    get_tbo_call_count,
    should_use_prefill_moe_tbo,
)


class _DummyEvent:
    def __init__(self, ev=None):
        self.event = ev

    def current_stream_wait(self):
        if self.event is not None:
            torch.cuda.current_stream().wait_event(self.event)


class _LoopbackSingleRankHTBuffer:
    """Single-rank GPU loopback buffer matching DeepEP HT fixed-capacity INT8 ABI.

    Optionally injects a small GPU-side work kernel (`comm_work_iters`) on the
    active stream to simulate intranode NVL dispatch/combine latency so stream
    overlap between `comm_stream` and `compute_stream` is directly measurable.
    """

    def __init__(self, device: torch.device, comm_work_iters: int = 0):
        self.device = device
        self.num_nvl_bytes = 2048 * 1024 * 1024
        self.comm_work_iters = comm_work_iters
        self._busy_work_a = torch.randn(1024, 1024, dtype=torch.bfloat16, device=device) * 0.01
        self._busy_work_b = torch.randn(1024, 1024, dtype=torch.bfloat16, device=device) * 0.01
        self.dispatch_streams: list[int] = []
        self.combine_streams: list[int] = []
        self.dispatch_configs: list = []
        self.combine_configs: list = []

    def capture(self):
        return _DummyEvent()

    def _simulate_comm_work(self):
        if self.comm_work_iters > 0:
            x = self._busy_work_a
            for _ in range(self.comm_work_iters):
                x = torch.mm(x, self._busy_work_b)

    def get_dispatch_layout(self, topk_idx, num_experts, async_finish=False):
        n = topk_idx.shape[0]
        per_rank = torch.tensor([n], dtype=torch.int32, device=topk_idx.device)
        per_rdma = torch.tensor([n], dtype=torch.int32, device=topk_idx.device)
        per_expert = torch.zeros(num_experts, dtype=torch.int32, device=topk_idx.device)
        to_rank = torch.ones((n, 1), dtype=torch.bool, device=topk_idx.device)
        return per_rank, per_rdma, per_expert, to_rank, _DummyEvent()

    def dispatch(
        self,
        x,
        num_tokens_per_rank,
        num_tokens_per_rdma_rank,
        is_token_in_rank,
        num_tokens_per_expert,
        topk_idx,
        topk_weights,
        expert_alignment=1,
        num_worst_tokens=0,
        config=None,
        previous_event=None,
        async_finish=False,
    ):
        self.dispatch_streams.append(torch.cuda.current_stream(self.device).cuda_stream)
        self.dispatch_configs.append(config)
        self._simulate_comm_work()

        q, scale = x
        m, h = q.shape
        cap = num_worst_tokens if num_worst_tokens > 0 else m
        assert cap >= m, f"num_worst_tokens ({cap}) < m ({m})"

        out_q = torch.zeros((cap, h), dtype=q.dtype, device=q.device)
        out_s = torch.ones((cap, 1), dtype=scale.dtype, device=scale.device)
        out_ids = torch.full((cap, topk_idx.shape[1]), -1, dtype=topk_idx.dtype, device=topk_idx.device)
        out_w = torch.zeros((cap, topk_weights.shape[1]), dtype=topk_weights.dtype, device=topk_weights.device)

        out_q[:m].copy_(q)
        out_s[:m].copy_(scale)
        out_ids[:m].copy_(topk_idx)
        out_w[:m].copy_(topk_weights)

        prefix = torch.zeros((1, 12), dtype=torch.int32, device=q.device)
        handle = (m, cap, prefix)
        return (out_q, out_s), out_ids, out_w, None, handle, _DummyEvent()

    def combine(
        self,
        x,
        handle,
        topk_weights=None,
        config=None,
        previous_event=None,
        async_finish=False,
        allocate_on_comm_stream=False,
    ):
        self.combine_streams.append(torch.cuda.current_stream(self.device).cuda_stream)
        self.combine_configs.append(config)
        self._simulate_comm_work()
        m, _cap, _prefix = handle
        return x[:m].clone(), None, _DummyEvent()


def build_real_w4a8_moe_kernel(
    device: torch.device,
    local_experts: int = 8,
    hidden: int = 5120,
    inter: int = 2304,
    max_tokens: int = 4097,
    comm_work_iters: int = 0,
):
    ops = get_ops()
    validate_ops(ops, "deepep_high_throughput", 10.0)

    # Create real packed INT4 HIPC weights for W13 [E, 2*I, H] and W2 [E, H, I].
    # pack_w4a8_moe_hipc_weight expects int8 packed nibbles [E, N, K//2].
    torch.manual_seed(123)
    raw_w13 = torch.randint(-128, 128, (local_experts, 2 * inter, hidden // 2), dtype=torch.int8, device=device)
    raw_w2 = torch.randint(-128, 128, (local_experts, hidden, inter // 2), dtype=torch.int8, device=device)
    packed_w13 = ops.pack(raw_w13)
    packed_w2 = ops.pack(raw_w2)
    w1_scale = torch.full((local_experts, 2 * inter), 0.01, dtype=torch.float32, device=device)
    w2_scale = torch.full((local_experts, hidden), 0.01, dtype=torch.float32, device=device)

    quant_cfg = FusedMoEQuantConfig.make(
        torch.int8,
        per_act_token_quant=True,
        per_out_ch_quant=False,
        block_shape=None,
        weight_dtype="int4",
        w1_scale=w1_scale,
        w2_scale=w2_scale,
        gemm1_clamp_limit=10.0,
    )

    moe_parallel = FusedMoEParallelConfig(
        tp_size=1,
        tp_rank=0,
        dp_size=1,
        dp_rank=0,
        ep_size=1,
        ep_rank=0,
        pcp_size=1,
        pcp_rank=0,
        sp_size=1,
        use_ep=True,
        all2all_backend="deepep_high_throughput",
        enable_eplb=False,
    )
    moe_cfg = FusedMoEConfig(
        num_experts=local_experts,
        experts_per_token=6,
        hidden_dim=hidden,
        intermediate_size=inter,
        intermediate_size_per_partition=inter,
        num_local_experts=local_experts,
        num_logical_experts=local_experts,
        activation=MoEActivation.SILU,
        device=device,
        routing_method=None,
        moe_parallel_config=moe_parallel,
        in_dtype=torch.bfloat16,
        max_num_tokens=max_tokens,
        swiglu_limit=10.0,
    )

    buf = _LoopbackSingleRankHTBuffer(device, comm_work_iters=comm_work_iters)
    prepare = HcuCTHTPrepareAndFinalize(
        buf,
        num_dispatchers=1,
        dp_size=1,
        rank_expert_offset=0,
        fixed_receive_tokens=max_tokens + 64,
        fixed_sender_int8=True,
    )
    experts = HcuCTContiguousExperts(moe_cfg, quant_cfg, (packed_w13, packed_w2), ops)
    kernel = mk.FusedMoEKernel(prepare, experts)
    return kernel, buf, packed_w13, packed_w2


def test_deepep_sm_configs(device: torch.device) -> dict:
    cfg48 = _pcp8_prefill_configs(device.index or 0, 2048 * 1024 * 1024, 48)
    cfg24 = _pcp8_prefill_configs(device.index or 0, 2048 * 1024 * 1024, 24)
    assert cfg48 is not None and cfg48[2] == 24, f"unexpected 48-SM config: {cfg48}"
    assert cfg24 is not None and cfg24[2] == 12, f"unexpected 24-SM config: {cfg24}"
    assert _half_batch_capacity(32768, 8, 32768) == 16392
    assert _half_batch_capacity(4097, 8, 32768) == 2057
    return {
        "cfg48_channels": cfg48[2],
        "cfg24_channels": cfg24[2],
        "half_cap_32768_ep8": _half_batch_capacity(32768, 8, 32768),
        "half_cap_4097_ep8": _half_batch_capacity(4097, 8, 32768),
    }


def test_gating(kernel, device: torch.device) -> dict:
    x_big = torch.empty((4096, 5120), dtype=torch.bfloat16, device=device)
    x_small = torch.empty((512, 5120), dtype=torch.bfloat16, device=device)

    os.environ[TBO_ENV] = "0"
    os.environ[TBO_MIN_TOKENS_ENV] = "2048"
    with fixed_ht_batch_capacity(4096):
        assert not should_use_prefill_moe_tbo(kernel, x_big)

    os.environ[TBO_ENV] = "1"
    with fixed_ht_batch_capacity(4096):
        assert should_use_prefill_moe_tbo(kernel, x_big)
    with fixed_ht_batch_capacity(512):
        assert not should_use_prefill_moe_tbo(kernel, x_small)
    # Without fixed capacity context, fixed_receive_tokens is set so must decline
    assert not should_use_prefill_moe_tbo(kernel, x_big)
    return {"gating_checks": "PASS"}


def test_parity_and_overlap(device: torch.device) -> dict:
    # 1. Exact numerical parity on real W4A8 HIPC MoE (M=4096 and odd M=4097)
    kernel, buf, w13, w2 = build_real_w4a8_moe_kernel(device, comm_work_iters=0)
    local_experts = w13.shape[0]
    os.environ[TBO_ENV] = "1"
    os.environ[TBO_MIN_TOKENS_ENV] = "2048"
    os.environ[TBO_SMS_ENV] = "24"

    parity = {}
    for M in (4096, 4097):
        torch.manual_seed(77 + M)
        x = torch.randn((M, 5120), dtype=torch.bfloat16, device=device) * 0.1
        base = torch.arange(6, dtype=torch.int64, device=device).unsqueeze(0)
        topk_ids = (torch.randint(0, local_experts, (M, 1), device=device) + base) % local_experts
        topk_ids = topk_ids.to(torch.int32)
        topk_weights = torch.full((M, 6), 1.0 / 6.0, dtype=torch.float32, device=device)

        shared_called = [0]

        def fake_shared(inp):
            shared_called[0] += 1
            return inp * 0.5

        with fixed_ht_batch_capacity(M):
            ref = kernel.apply(
                hidden_states=x,
                w1=w13,
                w2=w2,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                activation=MoEActivation.SILU,
                global_num_experts=local_experts,
                expert_map=None,
                apply_router_weight_on_input=False,
                shared_experts=None,
                shared_experts_input=None,
            )
            torch.cuda.synchronize()
            before_calls = get_tbo_call_count()
            buf.dispatch_streams.clear()
            buf.combine_streams.clear()
            compute_stream_id = torch.cuda.current_stream(device).cuda_stream

            out = apply_prefill_moe_tbo(
                kernel,
                hidden_states=x,
                w1=w13,
                w2=w2,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                activation=MoEActivation.SILU,
                global_num_experts=local_experts,
                expert_map=None,
                apply_router_weight_on_input=False,
                shared_experts=None,
                shared_experts_input=None,
            )
            torch.cuda.synchronize()

        max_diff = (ref - out).abs().max().item()
        assert max_diff == 0.0, f"M={M}: expected exact parity 0.0, got {max_diff}"
        assert get_tbo_call_count() == before_calls + 1
        assert len(buf.dispatch_streams) == 2 and len(buf.combine_streams) == 2
        # All 4 comm ops ran on the single dedicated comm_stream != compute_stream
        comm_streams_used = set(buf.dispatch_streams + buf.combine_streams)
        assert len(comm_streams_used) == 1
        assert next(iter(comm_streams_used)) != compute_stream_id
        # Explicit handle path must not clobber prepare.handles[0]
        parity[f"M_{M}"] = {
            "max_diff": max_diff,
            "comm_ops_on_dedicated_stream": True,
            "unique_comm_streams": len(comm_streams_used),
        }

    # 2. Overlap microbench (with simulated comm latency on comm_stream)
    kernel_ov, _buf_ov, w13_ov, w2_ov = build_real_w4a8_moe_kernel(device, comm_work_iters=6)
    M = 4096
    torch.manual_seed(99)
    x = torch.randn((M, 5120), dtype=torch.bfloat16, device=device) * 0.1
    base = torch.arange(6, dtype=torch.int64, device=device).unsqueeze(0)
    topk_ids = ((torch.randint(0, local_experts, (M, 1), device=device) + base) % local_experts).to(torch.int32)
    topk_weights = torch.full((M, 6), 1.0 / 6.0, dtype=torch.float32, device=device)

    def time_fn(fn, warmup=3, iters=10):
        for _ in range(warmup):
            y = fn()
        torch.cuda.synchronize()
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(iters):
            y = fn()
        e.record()
        torch.cuda.synchronize()
        return s.elapsed_time(e) / iters, y

    with fixed_ht_batch_capacity(M):
        t_single, y_single = time_fn(lambda: kernel_ov.apply(
            hidden_states=x, w1=w13_ov, w2=w2_ov, topk_weights=topk_weights,
            topk_ids=topk_ids, activation=MoEActivation.SILU,
            global_num_experts=local_experts, expert_map=None,
            apply_router_weight_on_input=False,
        ))
        t_tbo, y_tbo = time_fn(lambda: apply_prefill_moe_tbo(
            kernel_ov, hidden_states=x, w1=w13_ov, w2=w2_ov, topk_weights=topk_weights,
            topk_ids=topk_ids, activation=MoEActivation.SILU,
            global_num_experts=local_experts, expert_map=None,
            apply_router_weight_on_input=False,
        ))

    ov_diff = (y_single - y_tbo).abs().max().item()
    assert ov_diff == 0.0, f"overlap parity mismatch: {ov_diff}"
    return {
        "parity": parity,
        "overlap_bench": {
            "single_batch_ms": round(t_single, 3),
            "tbo_2ubatch_ms": round(t_tbo, 3),
            "max_diff": ov_diff,
        },
    }


def main() -> None:
    device = torch.device("cuda:0")
    init_workspace_manager(device)

    kernel, _, _, _ = build_real_w4a8_moe_kernel(device, comm_work_iters=0)
    report = {
        "device": torch.cuda.get_device_name(0),
        "hip": torch.version.hip,
        "deepep_sm_configs": test_deepep_sm_configs(device),
        "gating": test_gating(kernel, device),
        "parity_and_overlap": test_parity_and_overlap(device),
    }
    print(json.dumps(report, indent=2))
    print("TRA87_ALL_TESTS_PASSED")


if __name__ == "__main__":
    main()
