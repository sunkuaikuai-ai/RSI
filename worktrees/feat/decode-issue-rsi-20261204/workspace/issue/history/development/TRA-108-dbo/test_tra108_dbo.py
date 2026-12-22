#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""TRA-108 Phase 2 verification suite (Part A DeepEP + Part B V2 Decode DBO).

Runs CPU contract tests and real-GPU (`nmz30 HCU[7]`) DeepEP + 2-ubatch DBO
parity, HIP Graph capture/replay, and microbenchmarks.

Usage (inside vllm_033_1126_laibao on nmz30 with HIP_VISIBLE_DEVICES=7):
    PYTHONPATH="<lane>/DeepEP:<lane>/vllm-hcu/adapter_extension/src:$PYTHONPATH" \
        python3 test_tra108_dbo.py --gpu
"""
from __future__ import annotations

import argparse
import os
import sys
import threading
import time
from contextlib import ExitStack, contextmanager
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch


@contextmanager
def _env_override(**updates: str | None):
    prev = {k: os.environ.get(k) for k in updates}
    try:
        for k, v in updates.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        yield
    finally:
        for k, v in prev.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _make_admitted_vllm_config(**overrides):
    hf_text = SimpleNamespace(
        hidden_size=5120,
        n_routed_experts=384,
        num_experts_per_tok=6,
        dspark_n_routed_experts=128,
        dspark_num_experts_per_tok=3,
        num_hidden_layers=40,
        engram_layer_ids=[1, 14],
        model_type="deepseek_v41_text",
    )
    hf_cfg = SimpleNamespace(
        model_type="deepseek_v41",
        text_config=hf_text,
        engram_layer_ids=[1, 14],
        sample_from_anchor=True,
    )
    model_config = SimpleNamespace(
        architecture="DeepseekV41ForCausalLM",
        hf_text_config=hf_text,
        hf_config=hf_cfg,
        is_encoder_decoder=False,
        enforce_eager=False,
    )
    draft_hf = SimpleNamespace(
        model_type="deepseek_v41",
        sample_from_anchor=True,
    )
    draft_mc = SimpleNamespace(
        hf_config=draft_hf,
        enforce_eager=False,
    )
    parallel = SimpleNamespace(
        use_ubatching=True,
        enable_dbo=True,
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        prefill_context_parallel_size=1,
        decode_context_parallel_size=1,
        data_parallel_size=8,
        enable_expert_parallel=True,
        all2all_backend="deepep_low_latency",
        enable_eplb=False,
        enable_elastic_ep=False,
    )
    spec = SimpleNamespace(
        method="dspark",
        num_speculative_tokens=5,
        target_parallel_config=parallel,
        target_model_config=model_config,
        draft_model_config=draft_mc,
    )
    scheduler = SimpleNamespace(
        max_num_seqs=42,
        max_num_active_seqs=42,
        max_num_batched_tokens=256,
    )
    compilation = SimpleNamespace(
        cudagraph_mode=SimpleNamespace(name="FULL_DECODE_ONLY"),
        cudagraph_capture_sizes=[
            6, 12, 18, 24, 30, 36, 42, 48, 60, 72, 84, 96,
            108, 120, 144, 168, 192, 216, 240, 252,
        ],
    )
    kernel = SimpleNamespace(moe_backend="deep_gemm", monokernel=False)
    cfg = SimpleNamespace(
        use_v2_model_runner=True,
        parallel_config=parallel,
        model_config=model_config,
        speculative_config=spec,
        scheduler_config=scheduler,
        compilation_config=compilation,
        kernel_config=kernel,
        lora_config=None,
        is_mm_encoder_only=False,
        engram_config=None,
        quant_config=None,
    )
    for key, val in overrides.items():
        if "." in key:
            parent, attr = key.split(".", 1)
            setattr(getattr(cfg, parent), attr, val)
        else:
            setattr(cfg, key, val)
    return cfg


# =============================================================================
# Suite 1: CPU & Adapter Contract Tests (Part B Blockers)
# =============================================================================


def test_part_b_config_gates():
    from vllm.config.vllm import VllmConfig
    from hcu_vllm_das import dsv41_decode_dbo as dbo_mod

    # 1. Opt-in gate off -> never admits
    with _env_override(HCU_DSV41_DECODE_DBO="0"):
        cfg = _make_admitted_vllm_config()
        assert not dbo_mod.dbo_bridge_enabled()
        assert not dbo_mod.is_admitted_dsv41_decode_dbo(cfg)

    # 2. Opt-in gate on -> strict boundary checks
    with _env_override(HCU_DSV41_DECODE_DBO="1"):
        assert dbo_mod.dbo_bridge_enabled()
        assert dbo_mod.install_decode_dbo_support()

        cfg = _make_admitted_vllm_config()
        assert dbo_mod.is_admitted_dsv41_decode_dbo(cfg)

        # Negative cases MUST fail admission
        negatives = [
            {"use_v2_model_runner": False},
            {"parallel_config.use_ubatching": False},
            {"parallel_config.tensor_parallel_size": 2},
            {"parallel_config.pipeline_parallel_size": 2},
            {"parallel_config.prefill_context_parallel_size": 2},
            {"parallel_config.decode_context_parallel_size": 2},
            {"parallel_config.data_parallel_size": 1},
            {"parallel_config.enable_expert_parallel": False},
            {"parallel_config.all2all_backend": "deepep_high_throughput"},
            {"parallel_config.enable_eplb": True},
            {"parallel_config.enable_elastic_ep": True},
            {"kernel_config.moe_backend": "triton"},
            {"kernel_config.monokernel": True},
            {"lora_config": object()},
            {"is_mm_encoder_only": True},
            {"model_config.is_encoder_decoder": True},
            {"model_config.architecture": "DeepseekV3ForCausalLM"},
            {"speculative_config.method": "eagle"},
            {"compilation_config.cudagraph_mode": SimpleNamespace(name="PIECEWISE")},
        ]
        for neg in negatives:
            bad = _make_admitted_vllm_config(**neg)
            assert not dbo_mod.is_admitted_dsv41_decode_dbo(bad), f"Should reject {neg}"

        # Verify patched VllmConfig._resolve_and_verify_engram_config admits Engram
        cfg_engram = _make_admitted_vllm_config()
        VllmConfig._resolve_and_verify_engram_config(cfg_engram)
        assert cfg_engram.engram_config is not None
        assert cfg_engram.engram_config.cpu_offload is True
        assert cfg_engram.engram_config.dp_shared_memory is True

        # Verify patched _get_dbo_unsupported_features filters ONLY the 3 admitted reasons
        # Build a lightweight mock exposing attributes read by Core _get_dbo_unsupported_features
        class _FakeVllmCfg:
            def __init__(self, base, extra_lora=False, mm=True, hybrid=True):
                self.__dict__.update(base.__dict__)
                self.lora_config = object() if extra_lora else None
                self.model_config = SimpleNamespace(
                    **base.model_config.__dict__,
                    is_multimodal_model=mm,
                    is_hybrid=hybrid,
                    has_inner_state=False,
                    is_attention_free=False,
                    use_mla=True,
                )
                self.kv_transfer_config = None
                self.ec_transfer_config = None
                self.cache_config = SimpleNamespace(enable_prefix_caching=False)
                self.scheduler_config = SimpleNamespace(
                    **base.scheduler_config.__dict__,
                    async_scheduling=False,
                )
                self.compilation_config = SimpleNamespace(
                    **base.compilation_config.__dict__,
                    use_cudagraph=True,
                )

        ok_fake = _FakeVllmCfg(_make_admitted_vllm_config(), extra_lora=False)
        with _env_override(VLLM_USE_V2_MODEL_RUNNER="1"):
            reasons_ok = VllmConfig._get_dbo_unsupported_features(ok_fake)
            assert reasons_ok == [], f"Expected empty unsupported list, got {reasons_ok}"

            # With LoRA enabled -> admission fails -> original unsupported reasons remain intact
            lora_fake = _FakeVllmCfg(_make_admitted_vllm_config(), extra_lora=True)
            reasons_lora = VllmConfig._get_dbo_unsupported_features(lora_fake)
            assert "dual batch overlap with LoRA" in reasons_lora, f"LoRA must remain rejected: {reasons_lora}"

        # Without VLLM_USE_V2_MODEL_RUNNER -> Core still gates DBO on V2 runner
        with _env_override(VLLM_USE_V2_MODEL_RUNNER=None):
            reasons_no_v2 = VllmConfig._get_dbo_unsupported_features(ok_fake)
            assert reasons_no_v2 == ["dual batch overlap"], f"Expected V2 gate, got {reasons_no_v2}"

    print("[PASS] test_part_b_config_gates")


def test_part_b_dspark_backend_and_entry_reset():
    from hcu_vllm_das import dspark_backend, dspark_ll
    from hcu_vllm_das.moe.ct_w4a8_prepare import HcuCTLLPrepareAndFinalize

    # 1. Verify dspark_ll pinned layout eliminates in-graph clean_low_latency_buffer
    class _FakeBuffer:
        def __init__(self, support_pin: bool):
            self.cleans = []
            self.pinned = 0
            if support_pin:
                self.set_low_latency_layout_num_experts = self._set_pin

        def _set_pin(self, n: int):
            self.pinned = n

        def clean_low_latency_buffer(self, cap, hidden, experts, quant_group_size=0, num_topk=6):
            self.cleans.append((cap, hidden, experts, quant_group_size, num_topk))

    with _env_override(HCU_DSV41_LL_PINNED_LAYOUT="1"):
        buf = _FakeBuffer(support_pin=True)
        assert dspark_ll._maybe_pin_shared_layout(buf, 256) is True
        assert buf.pinned == 384
        assert len(buf.cleans) == 1  # one-time startup clean only!

        # Second call is idempotent (0 extra cleans)
        assert dspark_ll._maybe_pin_shared_layout(buf, 256) is True
        assert len(buf.cleans) == 1

    # 2. Verify install_model_entry_reset hook skips in-graph clean when pinned,
    #    and skips ubatch 1 on unpatched fallback!
    class _DummyModel(torch.nn.Module):
        def forward(self, x):
            return x

    # Test with patched SharedIPCManager policy stub
    for pinned_mode in (True, False):
        buf = _FakeBuffer(support_pin=pinned_mode)
        if pinned_mode:
            with _env_override(HCU_DSV41_LL_PINNED_LAYOUT="1"):
                dspark_ll._maybe_pin_shared_layout(buf, 256)
        startup_cleans = len(buf.cleans)
        assert startup_cleans == (1 if pinned_mode else 0)

        # Emulate hook directly using SharedIPCManager + dummy EP group
        from vllm.v1.worker import ubatching

        orig_get_ep = None
        import vllm.model_executor.layers.fused_moe.all2all_utils as a2a_utils

        from vllm.distributed.device_communicators.all2all import DeepEPLLAll2AllManager

        class _FakeNativeMgr(DeepEPLLAll2AllManager):
            def __init__(self):
                self.internode = False
                self.world_size = 8
                self.dp_world_size = 8
                self.support_fault_tolerance = False

            def get_handle(self, kwargs):
                return buf

        orig_get_ep = a2a_utils.get_ep_all2all_manager
        orig_validate = dspark_ll.validate_legacy_ipc
        orig_native_req = dspark_backend.native_draft_ll_requested
        try:
            a2a_utils.get_ep_all2all_manager = lambda: _FakeNativeMgr()
            dspark_ll.validate_legacy_ipc = lambda cls, ws: None
            dspark_backend.native_draft_ll_requested = lambda cfg: True
            cfg = _make_admitted_vllm_config()
            m_target = _DummyModel()
            m_draft = _DummyModel()
            assert dspark_ll.install_model_entry_reset(m_target, cfg, 384) is True
            assert dspark_ll.install_model_entry_reset(m_draft, cfg, 128) is True

            # Single-ubatch calls
            m_target(torch.zeros(1))
            m_draft(torch.zeros(1))
            if pinned_mode:
                assert len(buf.cleans) == startup_cleans, "Pinned layout must do 0 in-graph cleans"
            else:
                assert len(buf.cleans) == 2, "Fallback must clean on single-ubatch target+draft"
                # Simulate active DBO ubatch 1 -> MUST skip clean!
                tid = threading.get_ident()
                ubatching._THREAD_ID_TO_CONTEXT[tid] = 1
                try:
                    m_target(torch.zeros(1))
                    assert len(buf.cleans) == 2, "Fallback DBO ubatch 1 must NOT wipe buffers[0]"
                    ubatching._THREAD_ID_TO_CONTEXT[tid] = 0
                    m_target(torch.zeros(1))
                    assert len(buf.cleans) == 3, "Fallback DBO ubatch 0 cleans once"
                finally:
                    ubatching._THREAD_ID_TO_CONTEXT.pop(tid, None)
        finally:
            a2a_utils.get_ep_all2all_manager = orig_get_ep
            dspark_ll.validate_legacy_ipc = orig_validate
            dspark_backend.native_draft_ll_requested = orig_native_req

    # 3. Verify HcuCTLLPrepareAndFinalize forbids reset_before_dispatch under DBO
    from vllm.model_executor.layers.fused_moe.config import FusedMoEQuantConfig
    from vllm.v1.worker import ubatching

    prep = HcuCTLLPrepareAndFinalize(
        _FakeBuffer(False),
        max_tokens_per_rank=256,
        num_dispatchers=8,
        use_fp8_dispatch=False,
        reset_before_dispatch=True,
    )
    qcfg = FusedMoEQuantConfig.make(quant_dtype=torch.int8, per_act_token_quant=True)
    tid = threading.get_ident()
    ubatching._THREAD_ID_TO_CONTEXT[tid] = 0
    try:
        try:
            prep.prepare_async(
                torch.zeros(6, 5120, dtype=torch.bfloat16),
                torch.ones(6, 6, dtype=torch.float32),
                torch.zeros(6, 6, dtype=torch.int32),
                384,
                None,
                False,
                qcfg,
            )
            raise AssertionError("Expected RuntimeError for reset_before_dispatch under DBO")
        except RuntimeError as exc:
            assert "incompatible with DBO" in str(exc)
    finally:
        ubatching._THREAD_ID_TO_CONTEXT.pop(tid, None)

    # 4. Verify dspark_backend._validate admits shared LL under HCU_DSV41_DECODE_DBO=1
    #    and still rejects DBO when HCU_DSV41_DECODE_DBO=0
    from hcu_vllm_das import dspark_agrs

    orig_quant_kind = dspark_agrs._owned_quant_kind
    orig_is_draft = dspark_agrs.is_owned_draft
    orig_val_ipc = dspark_ll.validate_legacy_ipc
    try:
        dspark_agrs._owned_quant_kind = lambda cfg: "ct_w4a8"
        dspark_agrs.is_owned_draft = lambda cfg: False
        dspark_ll.validate_legacy_ipc = lambda cls, ws: None
        cfg = _make_admitted_vllm_config()
        with _env_override(HCU_DSV41_DECODE_DBO="1"):
            dspark_backend._validate(cfg)
        with _env_override(HCU_DSV41_DECODE_DBO="0"):
            try:
                dspark_backend._validate(cfg)
                raise AssertionError("Expected ValueError when HCU_DSV41_DECODE_DBO=0 and enable_dbo=True")
            except ValueError:
                pass
    finally:
        dspark_agrs._owned_quant_kind = orig_quant_kind
        dspark_agrs.is_owned_draft = orig_is_draft
        dspark_ll.validate_legacy_ipc = orig_val_ipc

    print("[PASS] test_part_b_dspark_backend_and_entry_reset")


def test_part_b_merge_slices_and_lookback():
    from vllm.v1.worker.gpu import ubatch_utils as gpu_ubatch
    from vllm.v1.worker.ubatch_utils import UBatchSlice, maybe_create_ubatch_slices
    from hcu_vllm_das import dsv41_decode_dbo as dbo_mod

    with _env_override(HCU_DSV41_DECODE_DBO="1"):
        dbo_mod.install_decode_dbo_support()

        # 1. Nested aux hidden states merge (DSpark returns (hidden, [aux0, aux1, aux2]))
        h0 = torch.randn(12, 5120, dtype=torch.bfloat16)
        h1 = torch.randn(6, 5120, dtype=torch.bfloat16)
        a0 = [torch.randn(12, 5120, dtype=torch.bfloat16) for _ in range(3)]
        a1 = [torch.randn(6, 5120, dtype=torch.bfloat16) for _ in range(3)]
        merged_h, merged_aux = gpu_ubatch.merge_ubatch_outputs([(h0, a0), (h1, a1)])
        assert torch.equal(merged_h, torch.cat([h0, h1], dim=0))
        assert isinstance(merged_aux, list) and len(merged_aux) == 3
        for idx in range(3):
            assert torch.equal(merged_aux[idx], torch.cat([a0[idx], a1[idx]], dim=0))

        # Plain tensor merge still works
        assert torch.equal(gpu_ubatch.merge_ubatch_outputs([h0, h1]), torch.cat([h0, h1], dim=0))

        # 2. Request-aligned splits for ALL 20 serve_d.sh buckets (Q=6)
        buckets = [6, 12, 18, 24, 30, 36, 42, 48, 60, 72, 84, 96, 108, 120, 144, 168, 192, 216, 240, 252]
        for M in buckets:
            if M < 12:
                continue  # M=6 has only 1 request; below dbo_decode_token_threshold
            n_reqs = M // 6
            ib = SimpleNamespace(
                num_reqs=n_reqs,
                num_reqs_after_padding=n_reqs,
                num_tokens=M,
                num_tokens_after_padding=M,
                num_scheduled_tokens=np.full(n_reqs, 6, dtype=np.int32),
            )
            s0, s1 = gpu_ubatch.create_ubatch_slices(ib, 2)
            assert s0.num_tokens + s1.num_tokens == M
            assert s0.token_slice.stop % 6 == 0, f"M={M}: straddled token split {s0.token_slice}"
            assert s0.request_slice.stop == s1.request_slice.start, (
                f"M={M}: straddled request split {s0.request_slice} vs {s1.request_slice}"
            )
            assert s0.request_slice.start == 0 and s1.request_slice.stop == n_reqs
            if M in (18, 30, 42):
                expected_u0 = ((n_reqs + 1) // 2) * 6
                assert s0.num_tokens == expected_u0, f"M={M}: expected u0={expected_u0}, got {s0.num_tokens}"

            # Check lookback_token_ids slicing
            lb = torch.arange(n_reqs * 2, dtype=torch.int32).view(n_reqs, 2)
            inputs = {
                "input_ids": torch.arange(M, dtype=torch.int64),
                "positions": torch.arange(M, dtype=torch.int64),
                "lookback_token_ids": lb,
            }
            sub0 = dbo_mod.slice_model_inputs_with_lookback(inputs, s0, gpu_ubatch.slice_model_inputs)
            sub1 = dbo_mod.slice_model_inputs_with_lookback(inputs, s1, gpu_ubatch.slice_model_inputs)
            assert torch.equal(sub0["lookback_token_ids"], lb[s0.request_slice])
            assert torch.equal(sub1["lookback_token_ids"], lb[s1.request_slice])
            assert torch.equal(
                torch.cat([sub0["lookback_token_ids"], sub1["lookback_token_ids"]], dim=0), lb
            )

        # Partially-filled padded bucket (2 real reqs padded to M=18 / 3 reqs)
        ib_pad = SimpleNamespace(
            num_reqs=2,
            num_reqs_after_padding=3,
            num_tokens=12,
            num_tokens_after_padding=18,
            num_scheduled_tokens=np.array([6, 6], dtype=np.int32),
        )
        sp0, sp1 = gpu_ubatch.create_ubatch_slices(ib_pad, 2)
        assert sp0.token_slice == slice(0, 12) and sp1.token_slice == slice(12, 18)
        assert sp0.request_slice == slice(0, 2)

    print("[PASS] test_part_b_merge_slices_and_lookback")


# =============================================================================
# Suite 2 & 3: Real GPU Verification on nmz30 HCU[7]
# =============================================================================


def _init_single_gpu_deepep():
    import torch.distributed as dist
    import deep_ep

    assert torch.cuda.is_available(), "CUDA/HIP GPU required"
    dev_name = torch.cuda.get_device_name(0)
    print(f"[GPU] Device: {dev_name}, deep_ep={deep_ep.__file__}")
    if not dist.is_initialized():
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", str(29580 + (os.getpid() % 1000)))
        os.environ.setdefault("ROCSHMEM_BACKEND", "ipc")
        dist.init_process_group("nccl", rank=0, world_size=1)
    pg = dist.group.WORLD
    capacity = 256
    hidden = 5120
    rdma_bytes = deep_ep.Buffer.get_low_latency_rdma_size_hint(capacity, hidden, 1, 384)
    buf = deep_ep.Buffer(pg, num_rdma_bytes=rdma_bytes, low_latency_mode=True, num_qps_per_rank=384)
    assert buf.runtime.is_available()
    return buf, capacity, hidden


def _normalize_scales(scale: torch.Tensor) -> torch.Tensor:
    if scale.ndim == 2:
        return scale.unsqueeze(-1)
    return scale


def _reference_expert_identity(x_bf16, topk_ids, topk_weights, per_token_int8: bool):
    """Reference weighted combine over expert identity (with optional INT8 quant-dequant)."""
    if per_token_int8:
        amax = x_bf16.float().abs().amax(dim=-1, keepdim=True).clamp(min=1e-4)
        scale_inv = amax / 127.0
        q = torch.round(x_bf16.float() / scale_inv).clamp(-127, 127).to(torch.int8)
        x_eff = (q.float() * scale_inv).to(torch.bfloat16)
    else:
        x_eff = x_bf16
    w_sum = topk_weights.float().sum(dim=-1, keepdim=True)
    return (x_eff.float() * w_sum).to(torch.bfloat16)


def test_gpu_part_a_pinned_layout_graph_and_zero_copy(buf, capacity: int, hidden: int):
    print("\n=== Part A: Real-GPU DeepEP Pinned Layout, Zero-Clean Graph, Zero-Copy Bench ===")

    # 1. Pin shared layout to max_experts=384 + single startup clean
    assert buf.get_low_latency_buffer_idx() == 0
    buf.set_low_latency_layout_num_experts(384)
    assert buf.get_low_latency_layout_num_experts() == 384
    buf.clean_low_latency_buffer(capacity, hidden, 384, quant_group_size=0, num_topk=6)
    torch.cuda.synchronize()

    # 2. Repeated Target (384e, INT8, topk=6, 40L) <-> Draft (128e, BF16, topk=3, 5L)
    #    with ZERO in-graph clean_low_latency_buffer calls!
    torch.manual_seed(42)
    max_t_err = 0.0
    max_d_err = 0.0
    for cycle in range(3):
        M_t = [48, 96, 252][cycle]
        M_d = [40, 80, 210][cycle]
        # 40 Target layers (80 flips)
        x_t = torch.randn(M_t, hidden, dtype=torch.bfloat16, device="cuda") * 0.5
        for layer in range(40):
            ids_t = torch.stack(
                [torch.randperm(384, device="cuda")[:6] for _ in range(M_t)]
            ).to(torch.int64).contiguous()
            w_t = torch.softmax(torch.randn(M_t, 6, device="cuda"), dim=-1).float().contiguous()
            recv, cnt, handle, _, hook = buf.low_latency_dispatch(
                x_t, ids_t, w_t, capacity, 384,
                quant_type=1, quant_group_size=0, fp8_round_scale=False,
                async_finish=False, return_recv_hook=True,
            )
            hook()
            q, s = recv
            s3 = _normalize_scales(s)
            expert_out = (q.float() * s3).to(torch.bfloat16).contiguous()
            out_t = torch.empty_like(x_t)
            _, _, chook = buf.low_latency_combine(
                expert_out, ids_t, w_t, handle,
                zero_copy=False, async_finish=False, return_recv_hook=True, out=out_t,
            )
            chook()
            if layer in (0, 19, 39):
                ref_t = _reference_expert_identity(x_t, ids_t, w_t, per_token_int8=True)
                err = (out_t.float() - ref_t.float()).abs().max().item()
                max_t_err = max(max_t_err, err)
                # BF16 accumulation tolerance (<= 2 ULPs of BF16 ~ 0.02 at scale 0.5)
                assert err < 0.03, f"Target cycle {cycle} layer {layer} err={err}"
        assert buf.get_low_latency_buffer_idx() == 0, "Target (40L=80 flips) must return buffer_idx to 0"

        # 5 Draft layers (10 flips) — NO clean_low_latency_buffer!
        x_d = torch.randn(M_d, hidden, dtype=torch.bfloat16, device="cuda") * 0.5
        for layer in range(5):
            ids_d = torch.stack(
                [torch.randperm(128, device="cuda")[:3] for _ in range(M_d)]
            ).to(torch.int64).contiguous()
            w_d = torch.softmax(torch.randn(M_d, 3, device="cuda"), dim=-1).float().contiguous()
            recv_d, cnt_d, handle_d, _, hook_d = buf.low_latency_dispatch(
                x_d, ids_d, w_d, capacity, 128,
                quant_type=0, quant_group_size=0, fp8_round_scale=False,
                async_finish=False, return_recv_hook=True,
            )
            hook_d()
            out_d = torch.empty_like(x_d)
            _, _, chook_d = buf.low_latency_combine(
                recv_d, ids_d, w_d, handle_d,
                zero_copy=False, async_finish=False, return_recv_hook=True, out=out_d,
            )
            chook_d()
            ref_d = _reference_expert_identity(x_d, ids_d, w_d, per_token_int8=False)
            err_d = (out_d.float() - ref_d.float()).abs().max().item()
            max_d_err = max(max_d_err, err_d)
            assert err_d < 0.02, f"Draft cycle {cycle} layer {layer} err={err_d}"
        assert buf.get_low_latency_buffer_idx() == 0, "Draft (5L=10 flips) must return buffer_idx to 0"
    torch.cuda.synchronize()
    print(f"[PASS] Target(40L,384e)<->Draft(5L,128e) 3 cycles ZERO in-graph cleans: "
          f"max_target_err={max_t_err:.6f}, max_draft_err={max_d_err:.6f}, final_idx={buf.get_low_latency_buffer_idx()}")

    # 3. HIP Graph Capture & Multi-Step Replay (Target 40L + Draft 5L, ZERO clean, ZERO hipMemsetAsync)
    M_gt, M_gd = 48, 40
    g_xt = torch.randn(M_gt, hidden, dtype=torch.bfloat16, device="cuda") * 0.5
    g_idst = torch.stack([torch.randperm(384, device="cuda")[:6] for _ in range(M_gt)]).to(torch.int64).contiguous()
    g_wt = torch.softmax(torch.randn(M_gt, 6, device="cuda"), dim=-1).float().contiguous()
    g_outt = torch.empty_like(g_xt)

    g_xd = torch.randn(M_gd, hidden, dtype=torch.bfloat16, device="cuda") * 0.5
    g_idsd = torch.stack([torch.randperm(128, device="cuda")[:3] for _ in range(M_gd)]).to(torch.int64).contiguous()
    g_wd = torch.softmax(torch.randn(M_gd, 3, device="cuda"), dim=-1).float().contiguous()
    g_outd = torch.empty_like(g_xd)

    def _run_target_40l(x, ids, w, out, with_entry_clean: bool):
        if with_entry_clean:
            buf.clean_low_latency_buffer(capacity, hidden, 384, quant_group_size=0, num_topk=6)
        cur = x
        for _ in range(40):
            recv, _, handle, _, hook = buf.low_latency_dispatch(
                cur, ids, w, capacity, 384,
                quant_type=1, quant_group_size=0, fp8_round_scale=False,
                async_finish=False, return_recv_hook=True,
            )
            hook()
            q, s = recv
            expert_out = (q.float() * _normalize_scales(s)).to(torch.bfloat16).contiguous()
            _, _, chook = buf.low_latency_combine(
                expert_out, ids, w, handle,
                zero_copy=False, async_finish=False, return_recv_hook=True, out=out,
            )
            chook()

    def _run_draft_5l(x, ids, w, out, with_entry_clean: bool):
        if with_entry_clean:
            buf.clean_low_latency_buffer(capacity, hidden, 128, quant_group_size=0, num_topk=3)
        for _ in range(5):
            recv, _, handle, _, hook = buf.low_latency_dispatch(
                x, ids, w, capacity, 128,
                quant_type=0, quant_group_size=0, fp8_round_scale=False,
                async_finish=False, return_recv_hook=True,
            )
            hook()
            _, _, chook = buf.low_latency_combine(
                recv, ids, w, handle,
                zero_copy=False, async_finish=False, return_recv_hook=True, out=out,
            )
            chook()

    # Warmup before capture
    s_cap = torch.cuda.Stream()
    with torch.cuda.stream(s_cap):
        _run_target_40l(g_xt, g_idst, g_wt, g_outt, with_entry_clean=False)
        _run_draft_5l(g_xd, g_idsd, g_wd, g_outd, with_entry_clean=False)
    torch.cuda.synchronize()
    assert buf.get_low_latency_buffer_idx() == 0

    g_target_noclean = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_target_noclean, stream=s_cap):
        _run_target_40l(g_xt, g_idst, g_wt, g_outt, with_entry_clean=False)
    assert buf.get_low_latency_buffer_idx() == 0

    g_draft_noclean = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_draft_noclean, stream=s_cap):
        _run_draft_5l(g_xd, g_idsd, g_wd, g_outd, with_entry_clean=False)
    assert buf.get_low_latency_buffer_idx() == 0

    # Also capture pure-DeepEP Target 40L A/B graphs (without dense 2GB FP32 cast noise)
    # so 1-rank clean_low_latency_buffer + zero-counter-memset savings measure cleanly.
    g_eout_static = torch.randn(384, capacity, hidden, dtype=torch.bfloat16, device="cuda") * 0.1

    def _run_target_40l_pure_ep(x, ids, w, eout, out, with_entry_clean: bool):
        if with_entry_clean:
            buf.clean_low_latency_buffer(capacity, hidden, 384, quant_group_size=0, num_topk=6)
        for _ in range(40):
            _, _, handle, _, hook = buf.low_latency_dispatch(
                x, ids, w, capacity, 384,
                quant_type=1, quant_group_size=0, fp8_round_scale=False,
                async_finish=False, return_recv_hook=True,
            )
            hook()
            _, _, chook = buf.low_latency_combine(
                eout, ids, w, handle,
                zero_copy=False, async_finish=False, return_recv_hook=True, out=out,
            )
            chook()

    g_target_ep_noclean = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_target_ep_noclean, stream=s_cap):
        _run_target_40l_pure_ep(g_xt, g_idst, g_wt, g_eout_static, g_outt, with_entry_clean=False)
    g_target_ep_clean = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_target_ep_clean, stream=s_cap):
        _run_target_40l_pure_ep(g_xt, g_idst, g_wt, g_eout_static, g_outt, with_entry_clean=True)
    g_draft_clean = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_draft_clean, stream=s_cap):
        _run_draft_5l(g_xd, g_idsd, g_wd, g_outd, with_entry_clean=True)
    torch.cuda.synchronize()

    # Multi-step alternating Target -> Draft replay with fresh inputs each step!
    for step in range(5):
        g_xt.copy_(torch.randn_like(g_xt) * 0.5)
        g_xd.copy_(torch.randn_like(g_xd) * 0.5)
        g_target_noclean.replay()
        g_draft_noclean.replay()
        torch.cuda.synchronize()
        ref_gt = _reference_expert_identity(g_xt, g_idst, g_wt, per_token_int8=True)
        ref_gd = _reference_expert_identity(g_xd, g_idsd, g_wd, per_token_int8=False)
        err_gt = (g_outt.float() - ref_gt.float()).abs().max().item()
        err_gd = (g_outd.float() - ref_gd.float()).abs().max().item()
        assert err_gt < 0.03 and err_gd < 0.02, f"Graph replay step {step} err_t={err_gt}, err_d={err_gd}"
    print("[PASS] Alternating 40L Target + 5L Draft HIP Graph replay (5 steps, 0 cleans, 0 counter memsets)")

    # 4. Microbench clean_low_latency_buffer + Target/Draft Graph A/B
    def _bench_graph(g, iters=30, warmup=5):
        for _ in range(warmup):
            g.replay()
        torch.cuda.synchronize()
        ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        ev0.record()
        for _ in range(iters):
            g.replay()
        ev1.record()
        torch.cuda.synchronize()
        return ev0.elapsed_time(ev1) / iters  # ms

    # Standalone clean_low_latency_buffer graph (1-rank baseline)
    g_clean_only = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_clean_only, stream=s_cap):
        buf.clean_low_latency_buffer(capacity, hidden, 384, quant_group_size=0, num_topk=6)
    clean_1r_us = _bench_graph(g_clean_only, iters=100, warmup=10) * 1000.0
    t_clean_ms = _bench_graph(g_target_ep_clean, iters=50, warmup=10)
    t_noclean_ms = _bench_graph(g_target_ep_noclean, iters=50, warmup=10)
    d_clean_ms = _bench_graph(g_draft_clean, iters=50, warmup=10)
    d_noclean_ms = _bench_graph(g_draft_noclean, iters=50, warmup=10)
    print(f"[BENCH] clean_low_latency_buffer (1-rank IPC, 384e): {clean_1r_us:.2f} us/call "
          f"(8-rank nmz10 trace w/ dual-barrier skew: 231.8 us Target + 89.6 us Draft = 321.4 us)")
    print(f"[BENCH] Target 40L pure-EP Graph (M={M_gt}): with_clean={t_clean_ms:.3f} ms vs pinned_noclean={t_noclean_ms:.3f} ms "
          f"(delta={t_clean_ms - t_noclean_ms:+.3f} ms)")
    print(f"[BENCH] Draft  5L  Graph (M={M_gd}): with_clean={d_clean_ms:.3f} ms vs pinned_noclean={d_noclean_ms:.3f} ms "
          f"(delta={d_clean_ms - d_noclean_ms:+.3f} ms)")

    # 5. zero_copy=True (strided get_next_low_latency_combine_buffer) vs zero_copy=False parity & microbench
    print("\n--- Part A.2: zero_copy=True (strided) vs zero_copy=False Parity & IPC Microbench ---")
    for M_zc in (12, 48, 96, 192, 252):
        x_zc = torch.randn(M_zc, hidden, dtype=torch.bfloat16, device="cuda") * 0.5
        ids_zc = torch.stack([torch.randperm(384, device="cuda")[:6] for _ in range(M_zc)]).to(torch.int64).contiguous()
        w_zc = torch.softmax(torch.randn(M_zc, 6, device="cuda"), dim=-1).float().contiguous()

        # Run dispatch once to get real handle + quantized activations
        recv, _, handle, _, hook = buf.low_latency_dispatch(
            x_zc, ids_zc, w_zc, capacity, 384,
            quant_type=1, quant_group_size=0, fp8_round_scale=False,
            async_finish=False, return_recv_hook=True,
        )
        hook()
        q, s = recv
        expert_out = (q.float() * _normalize_scales(s)).to(torch.bfloat16).contiguous()

        # Verify zero_copy=True with strided combine buffer (formerly crashed deep_ep.cu:2172!)
        zc_buf = buf.get_next_low_latency_combine_buffer(handle)
        assert not zc_buf.is_contiguous(), f"Expected strided combine buffer, got stride={zc_buf.stride()}"
        zc_buf.copy_(expert_out)
        out_zc = torch.empty_like(x_zc)
        _, _, chook_zc = buf.low_latency_combine(
            zc_buf, ids_zc, w_zc, handle,
            zero_copy=True, async_finish=False, return_recv_hook=True, out=out_zc,
        )
        chook_zc()

        # Run zero_copy=False on identical inputs
        recv2, _, handle2, _, hook2 = buf.low_latency_dispatch(
            x_zc, ids_zc, w_zc, capacity, 384,
            quant_type=1, quant_group_size=0, fp8_round_scale=False,
            async_finish=False, return_recv_hook=True,
        )
        hook2()
        q2, s2 = recv2
        expert_out2 = (q2.float() * _normalize_scales(s2)).to(torch.bfloat16).contiguous()
        out_reg = torch.empty_like(x_zc)
        _, _, chook_reg = buf.low_latency_combine(
            expert_out2, ids_zc, w_zc, handle2,
            zero_copy=False, async_finish=False, return_recv_hook=True, out=out_reg,
        )
        chook_reg()
        torch.cuda.synchronize()
        diff_zc = (out_zc.float() - out_reg.float()).abs().max().item()
        assert diff_zc == 0.0, f"zero_copy=True mismatch at M={M_zc}: max_diff={diff_zc}"

        # Microbench combine-only (2 ops per graph so buffer_idx stays even!)
        # Warm both graphs before measuring to avoid clock ramp bias; also measure
        # copy + zero_copy=True (what happens without strided GEMM2 epilogue).
        g_comb_reg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_comb_reg, stream=s_cap):
            for _ in range(2):
                _, _, ch = buf.low_latency_combine(
                    expert_out2, ids_zc, w_zc, handle2,
                    zero_copy=False, async_finish=False, return_recv_hook=True, out=out_reg,
                )
                ch()
        g_comb_zc = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_comb_zc, stream=s_cap):
            for _ in range(2):
                _, _, ch = buf.low_latency_combine(
                    zc_buf, ids_zc, w_zc, handle2,
                    zero_copy=True, async_finish=False, return_recv_hook=True, out=out_zc,
                )
                ch()
        g_comb_zc_copy = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_comb_zc_copy, stream=s_cap):
            for _ in range(2):
                zc_buf.copy_(expert_out2)
                _, _, ch = buf.low_latency_combine(
                    zc_buf, ids_zc, w_zc, handle2,
                    zero_copy=True, async_finish=False, return_recv_hook=True, out=out_zc,
                )
                ch()
        # Interleaved warmup + timing to eliminate GPU boost clock bias
        _bench_graph(g_comb_reg, iters=10, warmup=10)
        _bench_graph(g_comb_zc, iters=10, warmup=10)
        reg_us = _bench_graph(g_comb_reg, iters=80, warmup=10) * 1000.0 / 2.0
        zc_us = _bench_graph(g_comb_zc, iters=80, warmup=10) * 1000.0 / 2.0
        zc_copy_us = _bench_graph(g_comb_zc_copy, iters=40, warmup=10) * 1000.0 / 2.0
        print(f"[BENCH] combine IPC M={M_zc:3d} (stride={zc_buf.stride(1)} vs 5120): "
              f"zero_copy=False {reg_us:6.2f} us | zero_copy=True {zc_us:6.2f} us | "
              f"copy+zc {zc_copy_us:7.2f} us | L1_diff={diff_zc:.1f}")

    # Restore clean state for subsequent tests
    buf.clean_low_latency_buffer(capacity, hidden, 384, quant_group_size=0, num_topk=6)
    torch.cuda.synchronize()
    assert buf.get_low_latency_buffer_idx() == 0


def test_gpu_part_b_engram_staging_isolation():
    print("\n=== Part B.1: Real-GPU Engram Per-Ubatch Staging & Event Isolation ===")
    from vllm.models.deepseek_v41.common.engram import Engram
    from vllm.v1.worker.ubatching import (
        dbo_current_ubatch_id,
        dbo_yield,
        make_ubatch_contexts,
    )
    from vllm.forward_context import ForwardContext
    from hcu_vllm_das.dsv41_decode_dbo import bind_engram_ubatch_staging

    # Create a real Engram subclass instance (avoiding checkpoint tokenizer load)
    class _TestableEngram(Engram):
        def __init__(self, max_tokens: int, dim: int):
            torch.nn.Module.__init__(self)
            self._batch = None
            self.staged_rows = torch.zeros(max_tokens, 2, dim, dtype=torch.bfloat16, device="cuda")
            self._prefetch_stream = torch.cuda.Stream()
            self._prefetch_done = torch.cuda.Event()

        def prepare_embeddings(self, hash_ids: torch.Tensor) -> None:
            cur = torch.cuda.current_stream()
            self._prefetch_stream.wait_stream(cur)
            with torch.cuda.stream(self._prefetch_stream):
                # Write deterministic pattern derived from hash_ids into staged_rows
                n = hash_ids.shape[0]
                self.staged_rows[:n].copy_(hash_ids.to(torch.bfloat16).unsqueeze(-1).expand(n, 2, self.staged_rows.shape[-1]))
            self._prefetch_done.record(self._prefetch_stream)

        def _ready_rows(self, num_tokens: int) -> torch.Tensor:
            torch.cuda.current_stream().wait_event(self._prefetch_done)
            return self.staged_rows[:num_tokens].clone()

    class _MiniModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.engram1 = _TestableEngram(128, 64)
            self.engram14 = _TestableEngram(128, 64)

    # First prove WITHOUT bind_engram_ubatch_staging u1 overwrites u0!
    def _run_2ubatch_engram(model):
        compute_stream = torch.cuda.current_stream()
        comm_stream = torch.cuda.Stream()
        barrier = threading.Barrier(3)
        fcs = [ForwardContext(no_compile_layers={}, attn_metadata={}, slot_mapping={}) for _ in range(2)]
        ctxs = make_ubatch_contexts(2, compute_stream, comm_stream, fcs, barrier)
        h0 = torch.full((12, 2), 11.0, dtype=torch.float32, device="cuda")
        h1 = torch.full((12, 2), 37.0, dtype=torch.float32, device="cuda")
        inputs = [h0, h1]
        outs = [None, None]
        errs = []

        def _worker(ctx, h):
            try:
                torch.cuda.set_device(0)
                with ctx:
                    model.engram1.prepare_embeddings(h)
                    model.engram14.prepare_embeddings(h + 1.0)
                    dbo_yield()  # Layer 0 dispatch yield: u1 runs prepare_embeddings BEFORE u0 reads!
                    r1 = model.engram1._ready_rows(h.shape[0])
                    dbo_yield()  # Mid-network yield
                    r14 = model.engram14._ready_rows(h.shape[0])
                    outs[ctx.id] = (r1, r14)
            except BaseException as exc:
                errs.append(exc)

        threads = [threading.Thread(target=_worker, args=(ctxs[i], inputs[i])) for i in range(2)]
        for t in threads:
            t.start()
        barrier.wait()
        ctxs[0].cpu_wait_event.set()
        for t in threads:
            t.join()
        assert not errs, f"Engram ubatch worker error: {errs}"
        torch.cuda.synchronize()
        return outs

    unpatched = _MiniModel()
    unp_u0, unp_u1 = _run_2ubatch_engram(unpatched)
    # Without fix, u0 reads u1's value (37.0 instead of 11.0)!
    assert unp_u0[0].float().mean().item() == 37.0, "Expected unpatched Engram staging corruption"

    patched = _MiniModel()
    bound = bind_engram_ubatch_staging(patched)
    assert bound == 2
    p_u0, p_u1 = _run_2ubatch_engram(patched)
    assert torch.equal(p_u0[0], torch.full_like(p_u0[0], 11.0))
    assert torch.equal(p_u0[1], torch.full_like(p_u0[1], 12.0))
    assert torch.equal(p_u1[0], torch.full_like(p_u1[0], 37.0))
    assert torch.equal(p_u1[1], torch.full_like(p_u1[1], 38.0))
    print("[PASS] Engram per-ubatch staging verified: unpatched corrupted (11->37), "
          "patched exact bit-parity (u0=11/12, u1=37/38)")


def test_gpu_part_b_dbo_fused_moe_deepep_parity_and_graph(buf, capacity: int, hidden: int):
    print("\n=== Part B.2: Real-GPU 2-Ubatch Cooperative-Coroutine + FusedMoEKernel + "
          "HcuCTLLPrepareAndFinalize + Real DeepEP Parity & HIP Graph ===")
    import vllm.model_executor.layers.fused_moe.modular_kernel as mk
    from vllm.model_executor.layers.fused_moe.config import FusedMoEQuantConfig
    from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import TopKWeightAndReduceDelegate
    from vllm.forward_context import ForwardContext
    from vllm.v1.worker.ubatching import (
        dbo_current_ubatch_id,
        dbo_enabled,
        make_ubatch_contexts,
    )
    from hcu_vllm_das import dsv41_decode_dbo as dbo_mod
    from hcu_vllm_das.moe.ct_w4a8_prepare import HcuCTLLPrepareAndFinalize
    from hcu_vllm_das.moe.ct_w4a8_overlap import apply_ll_overlap, StreamBranch

    from vllm.v1.worker.workspace import init_workspace_manager

    init_workspace_manager(torch.device("cuda:0"), num_ubatches=2)
    # 1. Build real HcuCTLLPrepareAndFinalize on real compiled DeepEP Buffer (384e, ws=1)
    buf.set_low_latency_layout_num_experts(384)
    buf.clean_low_latency_buffer(capacity, hidden, 384, quant_group_size=0, num_topk=6)
    torch.cuda.synchronize()

    prep_fin = HcuCTLLPrepareAndFinalize(
        buf,
        max_tokens_per_rank=capacity,
        num_dispatchers=1,
        use_fp8_dispatch=False,
        preserve_agrs_quantization=False,
        reset_before_dispatch=False,
        enable_sbo=False,
    )

    # Trace recorder for verifying exact DBO interleaving order
    trace_events: list[str] = []
    record_trace = [False]

    orig_prepare_async = prep_fin.prepare_async
    orig_finalize_async = prep_fin.finalize_async

    def _traced_prepare_async(*args, **kwargs):
        uid = dbo_current_ubatch_id()
        if record_trace[0]:
            trace_events.append(f"u{uid}_disp_send")
        hook, receiver = orig_prepare_async(*args, **kwargs)

        def _traced_hook():
            if record_trace[0]:
                trace_events.append(f"u{uid}_disp_recv")
            return hook()

        return _traced_hook, receiver

    def _traced_finalize_async(*args, **kwargs):
        uid = dbo_current_ubatch_id()
        if record_trace[0]:
            trace_events.append(f"u{uid}_comb_send_enter")
        hook, receiver = orig_finalize_async(*args, **kwargs)

        def _traced_hook():
            if record_trace[0]:
                trace_events.append(f"u{uid}_comb_recv")
            return hook()

        return _traced_hook, receiver

    prep_fin.prepare_async = _traced_prepare_async
    prep_fin.finalize_async = _traced_finalize_async

    # 2. Real GPU Experts subclass of FusedMoEExpertsModular executing deterministic
    #    INT8-dequant + per-expert linear transform (matches DeepGEMM W4A8 contract:
    #    reads batched (E, T, K) int8 + fp32 scales + counts, writes (E, T, K) bf16).
    import triton
    import triton.language as tl

    @triton.jit
    def _masked_int8_expert_kernel(
        x_ptr, s_ptr, w_ptr, cnt_ptr, out_ptr,
        T_stride_e, T_stride_t, S_stride_e, S_stride_t, W_stride_e,
        K: tl.constexpr, BLOCK_K: tl.constexpr,
    ):
        e = tl.program_id(0)
        t = tl.program_id(1)
        cnt = tl.load(cnt_ptr + e)
        if t >= cnt:
            return
        scale = tl.load(s_ptr + e * S_stride_e + t * S_stride_t)
        for k0 in range(0, K, BLOCK_K):
            offs = k0 + tl.arange(0, BLOCK_K)
            mask = offs < K
            xv = tl.load(x_ptr + e * T_stride_e + t * T_stride_t + offs, mask=mask, other=0).to(tl.float32)
            wv = tl.load(w_ptr + e * W_stride_e + offs, mask=mask, other=0.0).to(tl.float32)
            ov = (xv * scale * wv).to(tl.bfloat16)
            tl.store(out_ptr + e * T_stride_e + t * T_stride_t + offs, ov, mask=mask)

    class _GpuBatchedInt8Experts(mk.FusedMoEExpertsModular):
        def __init__(self, moe_config, quant_config, max_num_tokens, num_dispatchers):
            super().__init__(
                moe_config,
                quant_config,
                max_num_tokens=max_num_tokens,
                num_dispatchers=num_dispatchers,
            )

        @staticmethod
        def activation_format() -> mk.FusedMoEActivationFormat:
            return mk.FusedMoEActivationFormat.BatchedExperts

        @staticmethod
        def _supports_current_device() -> bool:
            return True

        @staticmethod
        def _supports_no_act_and_mul() -> bool:
            return True

        @staticmethod
        def _supports_quant_scheme(weight_key, activation_key) -> bool:
            return True

        @staticmethod
        def _supports_activation(activation) -> bool:
            return True

        @staticmethod
        def _supports_parallel_config(moe_parallel_config) -> bool:
            return True

        @property
        def activation_formats(self):
            return (
                mk.FusedMoEActivationFormat.BatchedExperts,
                mk.FusedMoEActivationFormat.BatchedExperts,
            )

        def supports_expert_map(self) -> bool:
            return False

        def finalize_weight_and_reduce_impl(self) -> mk.TopKWeightAndReduce:
            return TopKWeightAndReduceDelegate()

        def workspace_shapes(self, M, N, K, topk, global_num_experts, local_num_experts, expert_tokens_meta, activation):
            # Minimal dummy workspaces; output is (E, T, K)
            return ((1,), (1,), (local_num_experts, M, K))

        def apply(
            self,
            output,
            hidden_states,
            w1,
            w2,
            topk_weights,
            topk_ids,
            activation,
            global_num_experts,
            expert_map,
            a1q_scale,
            a2_scale,
            workspace13,
            workspace2,
            expert_tokens_meta,
            apply_router_weight_on_input,
        ):
            uid = dbo_current_ubatch_id()
            if record_trace[0]:
                trace_events.append(f"u{uid}_moe_gemm")
            # hidden_states: [E, T, K] int8; a1q_scale: [E, T, 1] fp32; w1: [E, 1, K] bf16
            E, T, K = hidden_states.shape
            counts = expert_tokens_meta.expert_num_tokens
            assert counts is not None and tuple(counts.shape) == (E,)
            _masked_int8_expert_kernel[(E, T)](
                hidden_states, a1q_scale, w1, counts, output,
                hidden_states.stride(0), hidden_states.stride(1),
                a1q_scale.stride(0), a1q_scale.stride(1),
                w1.stride(0),
                K=K, BLOCK_K=1024,
            )
            return output

    quant_cfg = FusedMoEQuantConfig.make(
        quant_dtype=torch.int8,
        per_act_token_quant=True,
    )
    moe_cfg = SimpleNamespace(
        swiglu_limit=None,
        swiglu_alpha=None,
        swiglu_beta=None,
        activation_situ_beta=None,
        activation_situ_linear_beta=None,
        moe_parallel_config=SimpleNamespace(dp_size=1, use_ep=True, use_all2all_kernels=True),
    )
    experts = _GpuBatchedInt8Experts(moe_cfg, quant_cfg, capacity, 1)
    modular_kernel = mk.FusedMoEKernel(
        prepare_finalize=prep_fin,
        fused_experts=experts,
    )

    # Minimal SharedExperts adapter implementing Core's MK_INTERNAL_OVERLAPPED contract
    class _MiniSharedExperts:
        def __init__(self, w_shared: torch.Tensor, aux_stream: torch.cuda.Stream):
            self.w_shared = w_shared
            self._output = [None, None]
            self._stream = aux_stream
            self._hcu_ct_dispatch_branch = StreamBranch(aux_stream)

        @property
        def _output_idx(self) -> int:
            return dbo_current_ubatch_id()

        def _determine_shared_experts_order(self, x):
            from vllm.model_executor.layers.fused_moe.runner.shared_experts import SharedExpertsOrder
            return SharedExpertsOrder.MK_INTERNAL_OVERLAPPED

        def _layer(self, x):
            return x @ self.w_shared

        def __call__(self, x, order):
            uid = dbo_current_ubatch_id()
            if record_trace[0]:
                trace_events.append(f"u{uid}_shared_in_mk")
            self._output[uid] = x @ self.w_shared

        def pop_output(self):
            uid = dbo_current_ubatch_id()
            out = self._output[uid]
            self._output[uid] = None
            return out

    # 3. Multi-layer DSV4.1-like stack returning (hidden_states, [aux0, aux1, aux2])
    num_layers = 4  # 4 layers = 8 flips (1-ubatch) or 16 flips (2-ubatch)
    torch.manual_seed(1234)
    w_attn = [
        (torch.eye(hidden, dtype=torch.bfloat16, device="cuda") * 0.9
         + torch.randn(hidden, hidden, dtype=torch.bfloat16, device="cuda") * 0.002)
        for _ in range(num_layers)
    ]
    w_shared_mats = [
        torch.randn(hidden, hidden, dtype=torch.bfloat16, device="cuda") * 0.01
        for _ in range(num_layers)
    ]
    w_exp = [
        (0.5 + 0.5 * torch.rand(384, 1, hidden, dtype=torch.bfloat16, device="cuda"))
        for _ in range(num_layers)
    ]
    w_dummy2 = torch.empty(384, 1, 1, dtype=torch.bfloat16, device="cuda")
    aux_stream = torch.cuda.Stream()
    shared_mods = [_MiniSharedExperts(w_shared_mats[i], aux_stream) for i in range(num_layers)]

    def _forward_stack(x, topk_ids_list, topk_weights_list, use_ll_overlap_wrapper=False):
        h = x
        aux_list = []
        uid = dbo_current_ubatch_id()
        for lidx in range(num_layers):
            if record_trace[0]:
                trace_events.append(f"u{uid}_attn_L{lidx}")
            h = h @ w_attn[lidx]
            sh = shared_mods[lidx]
            from vllm.model_executor.layers.fused_moe.activation import MoEActivation
            mk_kwargs = dict(
                hidden_states=h,
                w1=w_exp[lidx],
                w2=w_dummy2,
                topk_ids=topk_ids_list[lidx],
                topk_weights=topk_weights_list[lidx],
                activation=MoEActivation.SILU,
                global_num_experts=384,
                expert_map=None,
                apply_router_weight_on_input=False,
                shared_experts=sh,
                shared_experts_input=h,
            )
            if use_ll_overlap_wrapper:
                routed = apply_ll_overlap(modular_kernel, mk_kwargs)
            else:
                routed = modular_kernel.apply(**mk_kwargs)
            shared_out = sh.pop_output()
            assert shared_out is not None
            h = h + routed + shared_out
            if lidx in (0, 2, 3):
                aux_list.append(h.clone())
        return h, aux_list

    def _run_2ubatch_eager(x, ids_list, w_list, split_tok):
        compute_stream = torch.cuda.current_stream()
        comm_stream = torch.cuda.Stream()
        barrier = threading.Barrier(3)
        fcs = [ForwardContext(no_compile_layers={}, attn_metadata={}, slot_mapping={}) for _ in range(2)]
        slices = [slice(0, split_tok), slice(split_tok, x.shape[0])]
        ctxs = make_ubatch_contexts(
            2, compute_stream, comm_stream, fcs, barrier, token_offsets=[0, split_tok]
        )
        outs = [None, None]
        errs = []

        def _worker(ctx, sl):
            try:
                torch.cuda.set_device(0)
                with ctx:
                    sub_x = x[sl]
                    sub_ids = [t[sl].contiguous() for t in ids_list]
                    sub_w = [t[sl].contiguous() for t in w_list]
                    outs[ctx.id] = _forward_stack(sub_x, sub_ids, sub_w)
            except BaseException as exc:
                errs.append(exc)

        threads = [threading.Thread(target=_worker, args=(ctxs[i], slices[i])) for i in range(2)]
        for t in threads:
            t.start()
        barrier.wait()
        ctxs[0].cpu_wait_event.set()
        for t in threads:
            t.join()
        assert not errs, f"2-ubatch worker error: {errs}"
        from vllm.v1.worker.gpu import ubatch_utils as gpu_ubatch
        return dbo_mod.merge_ubatch_outputs_nested(outs, gpu_ubatch.merge_ubatch_outputs)

    # 4. Verify interleaving trace + L1 exact parity across M=6..252!
    #    - M=6: single-ubatch + HCU_DSV41_LL_SHARED_OVERLAP=dispatch/aux non-regression!
    #    - M in [12, 18, 24, 30, 42, 48, 96, 144, 192, 252]: 2-ubatch DBO vs 1-ubatch reference!
    with _env_override(HCU_DSV41_DECODE_DBO="1"):
        dbo_mod.install_decode_dbo_support()

        # Non-regression at M=6 with HCU_DSV41_LL_SHARED_OVERLAP=dispatch and aux
        x6 = torch.randn(6, hidden, dtype=torch.bfloat16, device="cuda") * 0.25
        ids6 = [torch.stack([torch.randperm(384, device="cuda")[:6] for _ in range(6)]).to(torch.int32) for _ in range(num_layers)]
        w6 = [torch.softmax(torch.randn(6, 6, device="cuda"), dim=-1).float() for _ in range(num_layers)]
        with _env_override(HCU_DSV41_LL_SHARED_OVERLAP="off"):
            ref6_h, ref6_aux = _forward_stack(x6, ids6, w6, use_ll_overlap_wrapper=True)
        for mode in ("dispatch", "aux"):
            with _env_override(HCU_DSV41_LL_SHARED_OVERLAP=mode):
                got6_h, got6_aux = _forward_stack(x6, ids6, w6, use_ll_overlap_wrapper=True)
                torch.cuda.synchronize()
                d6 = (got6_h.float() - ref6_h.float()).abs().max().item()
                assert d6 == 0.0, f"M=6 HCU_DSV41_LL_SHARED_OVERLAP={mode} regressed: diff={d6}"
        print("[PASS] M=6 single-ubatch non-regression with HCU_DSV41_LL_SHARED_OVERLAP=dispatch/aux: max_abs_diff=0.0")

        # 2-ubatch DBO parity across all decode buckets M=12..252
        test_ms = [12, 18, 24, 30, 42, 48, 96, 144, 192, 252]
        for idx_m, M in enumerate(test_ms):
            n_reqs = M // 6
            split_tok = ((n_reqs + 1) // 2) * 6  # exact request-aligned split from Part B!
            x = torch.randn(M, hidden, dtype=torch.bfloat16, device="cuda") * 0.25
            # Deliberately pass int32 topk_ids to verify ct_w4a8_prepare int32->int64 conversion!
            ids_list = [
                torch.stack([torch.randperm(384, device="cuda")[:6] for _ in range(M)]).to(torch.int32)
                for _ in range(num_layers)
            ]
            w_list = [
                torch.softmax(torch.randn(M, 6, device="cuda"), dim=-1).float()
                for _ in range(num_layers)
            ]

            ref_h, ref_aux = _forward_stack(x, ids_list, w_list)
            assert buf.get_low_latency_buffer_idx() == 0
            # Exact per-slice single-ubatch reference (eliminates rocBLAS M-tile accumulation differences)
            ref0_h, ref0_aux = _forward_stack(
                x[:split_tok], [t[:split_tok] for t in ids_list], [t[:split_tok] for t in w_list]
            )
            ref1_h, ref1_aux = _forward_stack(
                x[split_tok:], [t[split_tok:] for t in ids_list], [t[split_tok:] for t in w_list]
            )
            ref_sliced_h = torch.cat([ref0_h, ref1_h], dim=0)
            ref_sliced_aux = [torch.cat([ref0_aux[k], ref1_aux[k]], dim=0) for k in range(len(ref0_aux))]
            assert buf.get_low_latency_buffer_idx() == 0

            if M == 18:
                trace_events.clear()
                record_trace[0] = True
            dbo_h, dbo_aux = _run_2ubatch_eager(x, ids_list, w_list, split_tok)
            if M == 18:
                record_trace[0] = False
            torch.cuda.synchronize()
            assert buf.get_low_latency_buffer_idx() == 0

            exact_h_diff = (dbo_h.float() - ref_sliced_h.float()).abs().max().item()
            exact_aux_diff = max(
                (dbo_aux[k].float() - ref_sliced_aux[k].float()).abs().max().item()
                for k in range(len(ref_sliced_aux))
            )
            full_h_diff = (dbo_h.float() - ref_h.float()).abs().max().item()
            full_cos = torch.nn.functional.cosine_similarity(
                dbo_h.float().flatten(), ref_h.float().flatten(), dim=0
            ).item()
            assert exact_h_diff == 0.0, f"M={M} DBO vs sliced 1-ubatch BIT-EXACT failed: {exact_h_diff}"
            assert exact_aux_diff == 0.0, f"M={M} DBO aux BIT-EXACT failed: {exact_aux_diff}"
            assert full_cos > 0.9999, f"M={M} full-batch cosine failed: {full_cos}"
            print(f"[PASS] Eager 2-ubatch DBO parity M={M:3d} (split={split_tok:3d}+{M-split_tok:3d}): "
                  f"exact_diff={exact_h_diff:.1f}, aux_exact={exact_aux_diff:.1f}, "
                  f"vs_full_cos={full_cos:.7f} (max={full_h_diff:.4f}), buf_idx=0")

        # Verify exact cooperative interleaving pattern recorded at M=18 (Layer 0 + Layer 1 + Exit)
        expected_prefix = [
            "u0_attn_L0",
            "u0_disp_send",
            "u1_attn_L0",
            "u0_disp_recv",
            "u1_disp_send",
            "u0_moe_gemm",
            "u0_comb_send_enter",
            "u1_disp_recv",
            "u0_shared_in_mk",
            "u1_moe_gemm",
            "u1_comb_send_enter",
            "u0_comb_recv",
            "u1_shared_in_mk",
            "u0_attn_L1",
            "u1_comb_recv",
            "u0_disp_send",
        ]
        assert trace_events[: len(expected_prefix)] == expected_prefix, (
            f"Interleaving mismatch!\nGot:      {trace_events[:len(expected_prefix)]}\n"
            f"Expected: {expected_prefix}"
        )
        assert trace_events[-1] == "u1_comb_recv", (
            f"Expected final u1_comb_recv on u0.__exit__(), got {trace_events[-4:]}"
        )
        print(f"[PASS] Verified exact DBO interleaving sequence ({len(trace_events)} events): "
              f"{' -> '.join(expected_prefix[:13])} -> ...")

        # 5. HIP Graph Capture & Multi-Step Replay of 2-Ubatch Cooperative Coroutines!
        print("\n--- Part B.3: 2-Ubatch Cooperative-Coroutine HIP Graph Capture & Multi-Step Replay ---")
        for M_g in (18, 48, 96, 252):
            n_reqs = M_g // 6
            split_tok = ((n_reqs + 1) // 2) * 6
            gx = torch.randn(M_g, hidden, dtype=torch.bfloat16, device="cuda") * 0.25
            gids = [
                torch.stack([torch.randperm(384, device="cuda")[:6] for _ in range(M_g)]).to(torch.int32)
                for _ in range(num_layers)
            ]
            gw = [
                torch.softmax(torch.randn(M_g, 6, device="cuda"), dim=-1).float()
                for _ in range(num_layers)
            ]

            capture_stream = torch.cuda.Stream()
            comm_stream = torch.cuda.Stream()
            slices = [slice(0, split_tok), slice(split_tok, M_g)]

            def _prepare_capturable():
                barrier = threading.Barrier(3)
                fcs = [ForwardContext(no_compile_layers={}, attn_metadata={}, slot_mapping={}) for _ in range(2)]
                ctxs = make_ubatch_contexts(
                    2, capture_stream, comm_stream, fcs, barrier, token_offsets=[0, split_tok]
                )
                outs = [None, None]
                errs = []

                @torch.inference_mode()
                def _worker(ctx, sl):
                    try:
                        torch.cuda.set_device(0)
                        for st in (capture_stream, comm_stream):
                            with torch.cuda.stream(st):
                                torch.cuda.current_blas_handle()
                        with ctx:
                            sub_x = gx[sl]
                            sub_ids = [t[sl] for t in gids]
                            sub_w = [t[sl] for t in gw]
                            outs[ctx.id] = _forward_stack(sub_x, sub_ids, sub_w)
                    except BaseException as exc:
                        errs.append(exc)

                threads = [threading.Thread(target=_worker, args=(ctxs[i], slices[i])) for i in range(2)]
                for t in threads:
                    t.start()
                barrier.wait()

                def _finish():
                    ctxs[0].cpu_wait_event.set()
                    for t in threads:
                        t.join()
                    assert not errs, f"Captured 2-ubatch error: {errs}"
                    from vllm.v1.worker.gpu import ubatch_utils as gpu_ubatch
                    return dbo_mod.merge_ubatch_outputs_nested(outs, gpu_ubatch.merge_ubatch_outputs)

                return _finish

            # Warmup on capture_stream
            fin_warm = _prepare_capturable()
            with torch.cuda.stream(capture_stream):
                _ = fin_warm()
            torch.cuda.synchronize()
            assert buf.get_low_latency_buffer_idx() == 0

            # Capture exact Core UBatchRunner pattern: threads parked before graph, finish() inside graph!
            fin_cap = _prepare_capturable()
            g_dbo = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_dbo, stream=capture_stream):
                g_out_h, g_out_aux = fin_cap()
            torch.cuda.synchronize()
            assert buf.get_low_latency_buffer_idx() == 0

            # Replay 5 steps with DIFFERENT inputs each step and verify BIT-EXACT L1 parity!
            worst_h = 0.0
            worst_aux = 0.0
            for step in range(5):
                gx.copy_(torch.randn_like(gx) * 0.25)
                for lidx in range(num_layers):
                    gids[lidx].copy_(
                        torch.stack([torch.randperm(384, device="cuda")[:6] for _ in range(M_g)]).to(torch.int32)
                    )
                    gw[lidx].copy_(torch.softmax(torch.randn(M_g, 6, device="cuda"), dim=-1).float())
                g_dbo.replay()
                torch.cuda.synchronize()
                r0_h, r0_aux = _forward_stack(
                    gx[:split_tok], [t[:split_tok] for t in gids], [t[:split_tok] for t in gw]
                )
                r1_h, r1_aux = _forward_stack(
                    gx[split_tok:], [t[split_tok:] for t in gids], [t[split_tok:] for t in gw]
                )
                ref_h = torch.cat([r0_h, r1_h], dim=0)
                ref_aux = [torch.cat([r0_aux[k], r1_aux[k]], dim=0) for k in range(len(r0_aux))]
                torch.cuda.synchronize()
                assert buf.get_low_latency_buffer_idx() == 0
                dh = (g_out_h.float() - ref_h.float()).abs().max().item()
                da = max((g_out_aux[k].float() - ref_aux[k].float()).abs().max().item() for k in range(len(ref_aux)))
                worst_h = max(worst_h, dh)
                worst_aux = max(worst_aux, da)
                assert dh == 0.0 and da == 0.0, f"Graph M={M_g} step={step}: dh={dh}, da={da}"

            # Also time 2-ubatch HIP Graph vs 1-ubatch HIP Graph on single GPU
            g_single = torch.cuda.CUDAGraph()
            with torch.cuda.stream(capture_stream):
                _forward_stack(gx, gids, gw)
            torch.cuda.synchronize()
            with torch.cuda.graph(g_single, stream=capture_stream):
                _forward_stack(gx, gids, gw)
            torch.cuda.synchronize()

            def _time_g(g, iters=25, warmup=5):
                for _ in range(warmup):
                    g.replay()
                torch.cuda.synchronize()
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                e0.record()
                for _ in range(iters):
                    g.replay()
                e1.record()
                torch.cuda.synchronize()
                return e0.elapsed_time(e1) / iters

            t1 = _time_g(g_single)
            t2 = _time_g(g_dbo)
            print(f"[PASS] HIP Graph 2-ubatch DBO M={M_g:3d} (5 replays): "
                  f"worst_h_diff={worst_h:.6f}, worst_aux_diff={worst_aux:.6f}, "
                  f"1u_graph={t1:.3f}ms, 2u_graph={t2:.3f}ms (1-GPU IPC loopback)")


def test_gpu_part_b_dual_stream_overlap_model():
    """Synthetic dual-stream comm-compute overlap verification inside HIP Graph on nmz30 HCU[7].

    Models 40 layers where each layer has:
      - compute_stream: BF16 GEMM work
      - comm_stream: 1-WG latency-bound wait (~90 us/layer, ~3.60 ms/40L matching
        nmz10 trace combine wait), using volatile global loads so LLVM cannot fold it.
    NOTE: Real 8-GPU DeepEP LL (return_recv_hook=True) hides inter-rank fabric transit
    and peer skew on compute_stream between non-blocking send and delayed recv_hook;
    this single-GPU test verifies BW1100 dual-stream HIP Graph overlap mechanics only.
    """
    print("\n=== Part B.4: Synthetic Dual-Stream Comm-Compute Overlap HIP Graph Microbench (40L) ===")
    import triton
    import triton.language as tl

    @triton.jit
    def _gpu_wait_kernel(ring_ptr, out_ptr, iters):
        # 1-WG dependent pointer-chase through a small ring buffer (cannot be folded by LLVM,
        # uses 1 CU and negligible HBM bandwidth, accurately modeling comm poll wait latency).
        idx = tl.load(ring_ptr)
        for _ in range(iters):
            idx = tl.load(ring_ptr + idx, volatile=True)
        tl.store(out_ptr, idx)

    # Small cyclic permutation of length 64 (each step is a dependent uncached load)
    ring = torch.arange(64, dtype=torch.int32, device="cuda")
    ring = (ring + 1) % 64
    wait_out = torch.zeros(1, dtype=torch.int32, device="cuda")

    # Calibrate pointer-chase iterations to ~90 us/call on nmz30 HCU[7] (3.60 ms / 40L)
    _gpu_wait_kernel[(1,)](ring, wait_out, 32)
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    calib_iters = 512
    e0.record()
    for _ in range(20):
        _gpu_wait_kernel[(1,)](ring, wait_out, calib_iters)
    e1.record()
    torch.cuda.synchronize()
    base_us = e0.elapsed_time(e1) * 1000.0 / 20.0
    target_iters = max(64, int(calib_iters * (90.0 / max(base_us, 1.0))))
    _gpu_wait_kernel[(1,)](ring, wait_out, target_iters)
    torch.cuda.synchronize()
    e0.record()
    for _ in range(40):
        _gpu_wait_kernel[(1,)](ring, wait_out, target_iters)
    e1.record()
    torch.cuda.synchronize()
    comm_40l_ms = e0.elapsed_time(e1)

    # Compute workload: [96, 5120] x [5120, 2048] x [2048, 5120] BF16 (half ubatch: 48 tokens)
    x_full = torch.randn(96, 5120, dtype=torch.bfloat16, device="cuda")
    w_comp = torch.randn(5120, 2048, dtype=torch.bfloat16, device="cuda")
    w_down = torch.randn(2048, 5120, dtype=torch.bfloat16, device="cuda")
    s_comp = torch.cuda.Stream()
    s_comm = torch.cuda.Stream()

    # Warmup
    with torch.cuda.stream(s_comp):
        _ = (x_full @ w_comp) @ w_down
        _ = (x_full[:48] @ w_comp) @ w_down
    with torch.cuda.stream(s_comm):
        _gpu_wait_kernel[(1,)](ring, wait_out, target_iters)
    torch.cuda.synchronize()

    # 1-ubatch serial 40L graph: compute -> wait -> comm(90us) -> wait (distinct events per layer)
    ev_ser_c = [torch.cuda.Event() for _ in range(40)]
    ev_ser_m = [torch.cuda.Event() for _ in range(40)]
    g_serial = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_serial, stream=s_comp):
        h = x_full
        for lidx in range(40):
            h = (h @ w_comp) @ w_down
            ev_ser_c[lidx].record(s_comp)
            s_comm.wait_event(ev_ser_c[lidx])
            with torch.cuda.stream(s_comm):
                _gpu_wait_kernel[(1,)](ring, wait_out, target_iters)
            ev_ser_m[lidx].record(s_comm)
            s_comp.wait_event(ev_ser_m[lidx])

    # 2-ubatch overlapped 40L graph: u0_comp -> u0_comm(45us) || u1_comp -> u1_comm(45us) || u0_next_comp
    # (Each ubatch sends half the tokens, total 40L comm work equals 1-ubatch 40L comm work.)
    half_iters = max(32, target_iters // 2)
    ev_u0_c = [torch.cuda.Event() for _ in range(40)]
    ev_u1_c = [torch.cuda.Event() for _ in range(40)]
    ev_u0_m = [torch.cuda.Event() for _ in range(40)]
    ev_u1_m = [torch.cuda.Event() for _ in range(40)]
    g_overlap = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_overlap, stream=s_comp):
        h0 = x_full[:48]
        h1 = x_full[48:]
        for lidx in range(40):
            if lidx > 0:
                s_comp.wait_event(ev_u0_m[lidx - 1])
            h0 = (h0 @ w_comp) @ w_down
            ev_u0_c[lidx].record(s_comp)
            s_comm.wait_event(ev_u0_c[lidx])
            with torch.cuda.stream(s_comm):
                _gpu_wait_kernel[(1,)](ring, wait_out, half_iters)
            ev_u0_m[lidx].record(s_comm)

            if lidx > 0:
                s_comp.wait_event(ev_u1_m[lidx - 1])
            h1 = (h1 @ w_comp) @ w_down
            ev_u1_c[lidx].record(s_comp)
            s_comm.wait_event(ev_u1_c[lidx])
            with torch.cuda.stream(s_comm):
                _gpu_wait_kernel[(1,)](ring, wait_out, half_iters)
            ev_u1_m[lidx].record(s_comm)
        s_comp.wait_event(ev_u0_m[-1])
        s_comp.wait_event(ev_u1_m[-1])

    def _bench(g, iters=20, warmup=5):
        for _ in range(warmup):
            g.replay()
        torch.cuda.synchronize()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(iters):
            g.replay()
        b.record()
        torch.cuda.synchronize()
        return a.elapsed_time(b) / iters

    t_ser = _bench(g_serial)
    t_ovl = _bench(g_overlap)
    saved = t_ser - t_ovl
    print(f"[BENCH-SYNTHETIC] 40L modeled comm={comm_40l_ms:.3f} ms (iters={target_iters}/L) | "
          f"1-ubatch serial={t_ser:.3f} ms | 2-ubatch overlapped={t_ovl:.3f} ms | "
          f"hidden={saved:+.3f} ms ({saved / max(comm_40l_ms, 1e-6) * 100:.1f}% of 40L comm)")
    assert t_ovl < t_ser, f"Expected dual-stream overlap speedup, got serial={t_ser}, overlap={t_ovl}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", action="store_true", help="Run real GPU tests on nmz30 HCU[7]")
    args = parser.parse_args()

    print("=== Suite 1: CPU & Adapter Contract Verification ===")
    test_part_b_config_gates()
    test_part_b_dspark_backend_and_entry_reset()
    test_part_b_merge_slices_and_lookback()

    if args.gpu:
        import torch.distributed as dist
        buf, capacity, hidden = _init_single_gpu_deepep()
        try:
            test_gpu_part_a_pinned_layout_graph_and_zero_copy(buf, capacity, hidden)
            test_gpu_part_b_engram_staging_isolation()
            test_gpu_part_b_dbo_fused_moe_deepep_parity_and_graph(buf, capacity, hidden)
            test_gpu_part_b_dual_stream_overlap_model()
        finally:
            if dist.is_initialized():
                dist.destroy_process_group()
    print("\nALL TRA-108 PHASE 2 TESTS PASSED!")


if __name__ == "__main__":
    main()
