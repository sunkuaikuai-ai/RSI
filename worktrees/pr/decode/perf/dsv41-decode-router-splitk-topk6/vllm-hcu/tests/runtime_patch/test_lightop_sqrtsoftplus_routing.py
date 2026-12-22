# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from vllm_hcu.model_executor.layers.fused_moe.sqrtsoftplus_routing import (
    can_use_lightop_sqrtsoftplus,
)
from vllm_hcu.patch.worker.op_opt.moe import patch_fused_topk_bias_router
from vllm_hcu.patch.worker.op_opt.moe._common import PatchCompatibilityError
from vllm_hcu.platforms import envs as henvs


class _CudaTensorMetadata:
    def __init__(self, shape: tuple[int, ...], dtype: torch.dtype) -> None:
        self.shape = shape
        self.dtype = dtype
        self.device = torch.device("cuda")

    def is_contiguous(self) -> bool:
        return True


def _module(name: str, **attributes: object) -> ModuleType:
    module = ModuleType(name)
    for key, value in attributes.items():
        setattr(module, key, value)
    return module


def _install_lightop_moe(
    monkeypatch: pytest.MonkeyPatch,
    **exports: object,
) -> ModuleType:
    lightop = _module("lightop")
    lightop.__path__ = []
    moe = _module("lightop.moe", **exports)
    lightop.moe = moe
    monkeypatch.setitem(sys.modules, "lightop", lightop)
    monkeypatch.setitem(sys.modules, "lightop.moe", moe)
    return moe


def _target_module(official_result: object) -> ModuleType:
    def original(
        topk_weights,
        topk_indices,
        token_expert_indices,
        gating_output,
        renormalize=False,
        e_score_correction_bias=None,
        input_tokens=None,
        hash_indices_table=None,
        routed_scaling_factor=1.0,
        bias_vl=None,
        image_sentinel_lo=0,
    ):
        del (
            topk_weights,
            topk_indices,
            token_expert_indices,
            gating_output,
            renormalize,
            e_score_correction_bias,
            input_tokens,
            hash_indices_table,
            routed_scaling_factor,
            bias_vl,
            image_sentinel_lo,
        )
        return official_result

    def orig_fused_topk_bias(
        hidden_states,
        gating_output,
        scoring_func,
        e_score_correction_bias,
        topk,
        renormalize,
        indices_type=None,
        input_tokens=None,
        hash_indices_table=None,
        routed_scaling_factor=1.0,
        bias_vl=None,
        image_sentinel_lo=0,
    ):
        del (
            hidden_states,
            gating_output,
            scoring_func,
            e_score_correction_bias,
            topk,
            renormalize,
            indices_type,
            input_tokens,
            hash_indices_table,
            routed_scaling_factor,
            bias_vl,
            image_sentinel_lo,
        )
        return official_result

    return _module(
        patch_fused_topk_bias_router.TARGET_MODULE,
        vllm_topk_softplus_sqrt=original,
        fused_topk_bias=orig_fused_topk_bias,
    )


def _call_patched(
    module: ModuleType,
    *,
    gating_output: object,
    correction_bias: object,
    input_tokens: torch.Tensor | None = None,
    hash_indices_table: torch.Tensor | None = None,
    bias_vl: torch.Tensor | None = None,
    image_sentinel_lo: int = 0,
):
    indices = torch.empty((2, 6), dtype=torch.int64)
    weights = torch.empty((2, 6), dtype=torch.float32)
    return module.vllm_topk_softplus_sqrt(
        weights,
        indices,
        torch.empty((2, 6), dtype=torch.int32),
        gating_output,
        True,
        correction_bias,
        input_tokens,
        hash_indices_table,
        1.5,
        bias_vl,
        image_sentinel_lo,
    )


def test_sqrtsoftplus_eligibility_accepts_supported_non_hash_metadata() -> None:
    logits = _CudaTensorMetadata((1024, 256), torch.float32)
    bias = _CudaTensorMetadata((256,), torch.float32)

    assert can_use_lightop_sqrtsoftplus(
        logits,
        bias,
        topk=6,
        input_tokens=None,
        hash_indices_table=None,
    )


@pytest.mark.parametrize(
    "logit_shape, bias_shape, topk, input_tokens, hash_table",
    (
        ((2, 128), (128,), 6, None, None),
        ((0, 256), (256,), 6, None, None),
        ((2, 256), (256,), 6, None, None),
        ((256, 256), (256,), 6, None, None),
        ((2, 256), (256,), 17, None, None),
        ((1024, 256), (256,), 16, None, None),
        ((2, 256), (255,), 6, None, None),
        ((2, 256), (256,), 6, torch.tensor([1]), torch.tensor([[1]])),
    ),
)
def test_sqrtsoftplus_eligibility_rejects_unsupported_metadata(
    logit_shape: tuple[int, ...],
    bias_shape: tuple[int, ...],
    topk: int,
    input_tokens: torch.Tensor | None,
    hash_table: torch.Tensor | None,
) -> None:
    assert not can_use_lightop_sqrtsoftplus(
        _CudaTensorMetadata(logit_shape, torch.float32),
        _CudaTensorMetadata(bias_shape, torch.float32),
        topk=topk,
        input_tokens=input_tokens,
        hash_indices_table=hash_table,
    )


def test_non_hash_sqrtsoftplus_uses_lightop_when_both_switches_are_enabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expected_weights = torch.tensor(
        [[0.75, 0.25, 0.0, 0.0, 0.0, 0.0]] * 2,
        dtype=torch.float32,
    )
    expected_ids = torch.tensor([[3, 7, 0, 0, 0, 0]] * 2, dtype=torch.int32)

    def lightop_gate(*args, **kwargs):
        del args, kwargs
        return expected_weights, expected_ids

    _install_lightop_moe(
        monkeypatch,
        moe_fused_gate_sqrtsoftplus=lightop_gate,
    )
    monkeypatch.setattr(henvs, "VLLM_HCU_USE_CUSTOM_OPS", True)
    monkeypatch.setattr(
        henvs,
        "VLLM_HCU_USE_LIGHTOP_SQRTSOFTPLUS_GATE",
        True,
        raising=False,
    )
    official_result = object()
    module = _target_module(official_result)
    patch_fused_topk_bias_router.apply_to_module(module)

    actual_weights, actual_ids = _call_patched(
        module,
        gating_output=_CudaTensorMetadata((1024, 256), torch.float32),
        correction_bias=_CudaTensorMetadata((256,), torch.float32),
    )

    assert actual_weights is expected_weights
    assert torch.equal(actual_ids, expected_ids.to(torch.int64))
    assert actual_ids.dtype is torch.int64


def test_sqrtsoftplus_patch_rejects_stale_wrapper() -> None:
    module = _target_module(object())
    assert patch_fused_topk_bias_router.apply_to_module(module)
    module.vllm_topk_softplus_sqrt = lambda *_args, **_kwargs: None

    with pytest.raises(PatchCompatibilityError, match="stale HCU MoE marker"):
        patch_fused_topk_bias_router.apply_to_module(module)


def test_sqrtsoftplus_kernel_failure_does_not_emit_success_marker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_hcu.model_executor.layers.fused_moe import sqrtsoftplus_routing

    messages: list[str] = []
    _install_lightop_moe(
        monkeypatch,
        moe_fused_gate_sqrtsoftplus=lambda *args, **kwargs: (_ for _ in ()).throw(
            RuntimeError("kernel failed")
        ),
    )
    monkeypatch.setattr(
        sqrtsoftplus_routing,
        "logger",
        SimpleNamespace(warning_once=messages.append),
    )

    with pytest.raises(RuntimeError, match="kernel failed"):
        sqrtsoftplus_routing.run_lightop_sqrtsoftplus(
            torch.empty((2, 256), dtype=torch.float32),
            torch.empty((256,), dtype=torch.float32),
            topk=6,
            renormalize=True,
            routed_scaling_factor=1.0,
            indices_dtype=torch.int32,
        )
    assert messages == []


@pytest.mark.parametrize("master, leaf", ((False, True), (True, False)))
def test_sqrtsoftplus_switches_preserve_official_fallback(
    monkeypatch: pytest.MonkeyPatch,
    master: bool,
    leaf: bool,
) -> None:
    _install_lightop_moe(
        monkeypatch,
        moe_fused_gate_sqrtsoftplus=lambda *args, **kwargs: pytest.fail(
            "disabled route must not execute LightOp"
        ),
    )
    monkeypatch.setattr(henvs, "VLLM_HCU_USE_CUSTOM_OPS", master)
    monkeypatch.setattr(
        henvs,
        "VLLM_HCU_USE_LIGHTOP_SQRTSOFTPLUS_GATE",
        leaf,
        raising=False,
    )
    official_result = object()
    module = _target_module(official_result)
    patch_fused_topk_bias_router.apply_to_module(module)

    assert _call_patched(
        module,
        gating_output=_CudaTensorMetadata((2, 256), torch.float32),
        correction_bias=_CudaTensorMetadata((256,), torch.float32),
    ) is official_result


def test_sqrtsoftplus_master_off_ignores_materialized_true_attribute(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_lightop_moe(
        monkeypatch,
        moe_fused_gate_sqrtsoftplus=lambda *args, **kwargs: pytest.fail(
            "master-off route must not execute LightOp"
        ),
    )
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    monkeypatch.setattr(henvs, "VLLM_HCU_USE_CUSTOM_OPS", True)
    monkeypatch.setattr(
        henvs,
        "VLLM_HCU_USE_LIGHTOP_SQRTSOFTPLUS_GATE",
        True,
        raising=False,
    )
    official_result = object()
    module = _target_module(official_result)
    patch_fused_topk_bias_router.apply_to_module(module)

    assert _call_patched(
        module,
        gating_output=_CudaTensorMetadata((1024, 256), torch.float32),
        correction_bias=_CudaTensorMetadata((256,), torch.float32),
    ) is official_result


def test_hash_routing_never_calls_lightop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_lightop_moe(
        monkeypatch,
        moe_fused_gate_sqrtsoftplus=lambda *args, **kwargs: pytest.fail(
            "hash routing must remain on the official vLLM operator"
        ),
    )
    monkeypatch.setattr(henvs, "VLLM_HCU_USE_CUSTOM_OPS", True)
    monkeypatch.setattr(
        henvs,
        "VLLM_HCU_USE_LIGHTOP_SQRTSOFTPLUS_GATE",
        True,
        raising=False,
    )
    official_result = object()
    module = _target_module(official_result)
    patch_fused_topk_bias_router.apply_to_module(module)

    assert _call_patched(
        module,
        gating_output=_CudaTensorMetadata((2, 256), torch.float32),
        correction_bias=_CudaTensorMetadata((256,), torch.float32),
        input_tokens=torch.tensor([1, 2], dtype=torch.int64),
        hash_indices_table=torch.tensor([[1], [2], [3]], dtype=torch.int64),
    ) is official_result


def test_vl_bias_routing_never_calls_lightop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_lightop_moe(
        monkeypatch,
        moe_fused_gate_sqrtsoftplus=lambda *args, **kwargs: pytest.fail(
            "VL bias routing must remain on the official vLLM operator"
        ),
    )
    monkeypatch.setattr(henvs, "VLLM_HCU_USE_CUSTOM_OPS", True)
    monkeypatch.setattr(
        henvs,
        "VLLM_HCU_USE_LIGHTOP_SQRTSOFTPLUS_GATE",
        True,
        raising=False,
    )
    official_result = object()
    module = _target_module(official_result)
    patch_fused_topk_bias_router.apply_to_module(module)

    assert _call_patched(
        module,
        gating_output=_CudaTensorMetadata((1024, 256), torch.float32),
        correction_bias=_CudaTensorMetadata((256,), torch.float32),
        input_tokens=torch.tensor([1, 2], dtype=torch.int64),
        bias_vl=torch.empty((256,), dtype=torch.float32),
        image_sentinel_lo=10,
    ) is official_result


def test_ineligible_hash_route_does_not_probe_optional_lightop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_hcu.model_executor.layers.fused_moe import sqrtsoftplus_routing

    monkeypatch.setattr(henvs, "VLLM_HCU_USE_CUSTOM_OPS", True)
    monkeypatch.setattr(
        henvs,
        "VLLM_HCU_USE_LIGHTOP_SQRTSOFTPLUS_GATE",
        True,
        raising=False,
    )
    monkeypatch.setattr(
        sqrtsoftplus_routing,
        "is_lightop_sqrtsoftplus_available",
        lambda: pytest.fail("ineligible input must not probe LightOp"),
    )
    official_result = object()
    module = _target_module(official_result)
    patch_fused_topk_bias_router.apply_to_module(module)

    assert _call_patched(
        module,
        gating_output=_CudaTensorMetadata((2, 256), torch.float32),
        correction_bias=_CudaTensorMetadata((256,), torch.float32),
        input_tokens=torch.tensor([1, 2], dtype=torch.int64),
        hash_indices_table=torch.tensor([[1], [2], [3]], dtype=torch.int64),
    ) is official_result


def test_hash_routing_uses_official_torch_fallback_when_compiled_op_is_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_lightop_moe(
        monkeypatch,
        moe_fused_gate_sqrtsoftplus=lambda *args, **kwargs: pytest.fail(
            "hash routing must not execute LightOp"
        ),
    )
    monkeypatch.setattr(henvs, "VLLM_HCU_USE_CUSTOM_OPS", True)
    monkeypatch.setattr(
        henvs,
        "VLLM_HCU_USE_LIGHTOP_SQRTSOFTPLUS_GATE",
        True,
        raising=False,
    )
    native_result = object()
    native_calls: list[tuple[object, ...]] = []

    def unavailable_original(
        topk_weights,
        topk_indices,
        token_expert_indices,
        gating_output,
        renormalize=False,
        e_score_correction_bias=None,
        input_tokens=None,
        hash_indices_table=None,
        routed_scaling_factor=1.0,
        bias_vl=None,
        image_sentinel_lo=0,
    ):
        del (
            topk_weights,
            topk_indices,
            token_expert_indices,
            gating_output,
            renormalize,
            e_score_correction_bias,
            input_tokens,
            hash_indices_table,
            routed_scaling_factor,
            bias_vl,
            image_sentinel_lo,
        )
        pytest.fail("missing compiled operator must not be invoked")

    def native_fallback(*args):
        native_calls.append(args)
        return native_result

    def orig_fused_topk_bias(
        hidden_states,
        gating_output,
        scoring_func,
        e_score_correction_bias,
        topk,
        renormalize,
        indices_type=None,
        input_tokens=None,
        hash_indices_table=None,
        routed_scaling_factor=1.0,
        bias_vl=None,
        image_sentinel_lo=0,
    ):
        del (
            hidden_states,
            gating_output,
            scoring_func,
            e_score_correction_bias,
            topk,
            renormalize,
            indices_type,
            input_tokens,
            hash_indices_table,
            routed_scaling_factor,
            bias_vl,
            image_sentinel_lo,
        )
        pytest.fail("missing compiled operator must not invoke fused_topk_bias")

    module = _module(
        patch_fused_topk_bias_router.TARGET_MODULE,
        vllm_topk_softplus_sqrt=unavailable_original,
        fused_topk_bias=orig_fused_topk_bias,
        _topk_softplus_sqrt_torch=native_fallback,
        torch=SimpleNamespace(ops=SimpleNamespace(_moe_C=SimpleNamespace())),
    )
    patch_fused_topk_bias_router.apply_to_module(module)

    assert _call_patched(
        module,
        gating_output=_CudaTensorMetadata((2, 256), torch.float32),
        correction_bias=_CudaTensorMetadata((256,), torch.float32),
        input_tokens=torch.tensor([1, 2], dtype=torch.int64),
        hash_indices_table=torch.tensor([[1], [2], [3]], dtype=torch.int64),
    ) is native_result
    assert len(native_calls) == 1
    assert native_calls[0][6].dtype is torch.int64
    assert native_calls[0][7].dtype is torch.int64


@pytest.mark.parametrize("missing_export", (None, object()))
def test_enabled_sqrtsoftplus_missing_operator_uses_official_fallback(
    monkeypatch: pytest.MonkeyPatch,
    missing_export: object,
) -> None:
    exports = (
        {}
        if missing_export is None
        else {"moe_fused_gate_sqrtsoftplus": missing_export}
    )
    _install_lightop_moe(monkeypatch, **exports)
    monkeypatch.setattr(henvs, "VLLM_HCU_USE_CUSTOM_OPS", True)
    monkeypatch.setattr(
        henvs,
        "VLLM_HCU_USE_LIGHTOP_SQRTSOFTPLUS_GATE",
        True,
        raising=False,
    )
    official_result = object()
    module = _target_module(official_result)
    patch_fused_topk_bias_router.apply_to_module(module)

    assert _call_patched(
        module,
        gating_output=_CudaTensorMetadata((2, 256), torch.float32),
        correction_bias=_CudaTensorMetadata((256,), torch.float32),
    ) is official_result


def _install_forward_context(
    monkeypatch: pytest.MonkeyPatch,
    *,
    available: bool,
    attn_metadata: object = None,
) -> None:
    vllm_pkg = sys.modules.get("vllm")
    if vllm_pkg is None:
        vllm_pkg = _module("vllm")
        vllm_pkg.__path__ = []
        monkeypatch.setitem(sys.modules, "vllm", vllm_pkg)
    fwd_ctx = SimpleNamespace(attn_metadata=attn_metadata)
    fc_mod = _module(
        "vllm.forward_context",
        is_forward_context_available=lambda: available,
        get_forward_context=lambda: fwd_ctx,
    )
    monkeypatch.setattr(vllm_pkg, "forward_context", fc_mod, raising=False)
    monkeypatch.setitem(sys.modules, "vllm.forward_context", fc_mod)


def _install_fake_adapter_topk_384_k6(
    monkeypatch: pytest.MonkeyPatch,
    *,
    fast_result: object | None = None,
    supported_fn=None,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    supported_calls: list[dict[str, object]] = []
    fast_calls: list[dict[str, object]] = []
    sentinel = fast_result if fast_result is not None else ("fast_w", "fast_idx")

    def fake_supported(gating_output, bias, **kwargs):
        supported_calls.append(
            {"gating_output": gating_output, "bias": bias, **kwargs}
        )
        if supported_fn is not None:
            return supported_fn(gating_output, bias, **kwargs)
        is_padding = kwargs.get("is_padding")
        if is_padding is not None and is_padding.shape[0] < gating_output.shape[0]:
            return False
        return True

    def fake_fast(gating_output, bias, **kwargs):
        fast_calls.append({"gating_output": gating_output, "bias": bias, **kwargs})
        return sentinel

    fake_mod = SimpleNamespace(
        supported_topk_384_k6=fake_supported,
        fused_topk_bias_384_k6=fake_fast,
    )
    monkeypatch.setattr(
        patch_fused_topk_bias_router,
        "_load_adapter_topk_384_k6",
        lambda: fake_mod,
    )
    return supported_calls, fast_calls


def _fused_router_module(fallback_result: object, get_padding_mask=None) -> tuple[ModuleType, list[dict[str, object]]]:
    fallback_calls: list[dict[str, object]] = []

    def vllm_topk_softplus_sqrt(
        topk_weights,
        topk_indices,
        token_expert_indices,
        gating_output,
        renormalize=False,
        e_score_correction_bias=None,
        input_tokens=None,
        hash_indices_table=None,
        routed_scaling_factor=1.0,
        bias_vl=None,
        image_sentinel_lo=0,
    ):
        del (
            topk_weights,
            topk_indices,
            token_expert_indices,
            gating_output,
            renormalize,
            e_score_correction_bias,
            input_tokens,
            hash_indices_table,
            routed_scaling_factor,
            bias_vl,
            image_sentinel_lo,
        )
        return None

    def fused_topk_bias(
        hidden_states,
        gating_output,
        scoring_func,
        e_score_correction_bias,
        topk,
        renormalize,
        indices_type=None,
        input_tokens=None,
        hash_indices_table=None,
        routed_scaling_factor=1.0,
        bias_vl=None,
        image_sentinel_lo=0,
    ):
        fallback_calls.append(
            {
                "num_tokens": gating_output.shape[0],
                "dtype": gating_output.dtype,
                "scoring_func": scoring_func,
            }
        )
        return fallback_result

    attrs: dict[str, object] = {
        "vllm_topk_softplus_sqrt": vllm_topk_softplus_sqrt,
        "fused_topk_bias": fused_topk_bias,
    }
    if get_padding_mask is not None:
        attrs["_get_padding_mask"] = get_padding_mask
    return _module(patch_fused_topk_bias_router.TARGET_MODULE, **attrs), fallback_calls


def _decode_dsv41_metadata(num_decodes: int = 4, num_decode_tokens: int = 12) -> dict[str, object]:
    return {
        "layer.0.swa": SimpleNamespace(
            num_decodes=num_decodes,
            num_prefills=0,
            num_decode_tokens=num_decode_tokens,
            num_prefill_tokens=0,
        ),
        "layer.0.indexer": SimpleNamespace(
            num_decodes=num_decodes,
            num_prefills=0,
            num_decode_tokens=num_decode_tokens,
            num_prefill_tokens=0,
            prefill=None,
        ),
        "layer.0.sparse_mla": SimpleNamespace(block_table=object()),
        "layer.0.compressor": SimpleNamespace(kv_lens=object()),
    }


def test_patch_targets_and_fused_topk_bias_signature_contract() -> None:
    assert patch_fused_topk_bias_router.TARGETS == (
        f"{patch_fused_topk_bias_router.TARGET_MODULE}.vllm_topk_softplus_sqrt",
        f"{patch_fused_topk_bias_router.TARGET_MODULE}.fused_topk_bias",
    )

    module, _ = _fused_router_module(object())
    module.fused_topk_bias = lambda hidden_states, gating_output: None
    with pytest.raises(PatchCompatibilityError, match="incompatible signature"):
        patch_fused_topk_bias_router.apply_to_module(module)

    ok_module, _ = _fused_router_module(object())
    assert patch_fused_topk_bias_router.apply_to_module(ok_module)
    ok_module.fused_topk_bias = lambda *_args, **_kwargs: None
    with pytest.raises(PatchCompatibilityError, match="stale HCU MoE marker"):
        patch_fused_topk_bias_router.apply_to_module(ok_module)


def test_fused_topk_bias_short_padding_mask_is_not_dropped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """F-001: shorter is_padding mask must pass through and fall back cleanly."""
    monkeypatch.delenv("HCU_VLLM_TOPK_384_K6", raising=False)
    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)
    _install_forward_context(
        monkeypatch, available=True, attn_metadata=_decode_dsv41_metadata()
    )
    supported_calls, fast_calls = _install_fake_adapter_topk_384_k6(monkeypatch)
    fallback_result = object()
    short_pad = torch.zeros((8,), dtype=torch.bool)
    module, fallback_calls = _fused_router_module(
        fallback_result, get_padding_mask=lambda _n: short_pad
    )
    patch_fused_topk_bias_router.apply_to_module(module)

    out = module.fused_topk_bias(
        _CudaTensorMetadata((12, 2048), torch.bfloat16),
        _CudaTensorMetadata((12, 384), torch.float32),
        "sqrtsoftplus",
        _CudaTensorMetadata((384,), torch.float32),
        6,
        True,
    )
    assert out is fallback_result
    assert len(fallback_calls) == 1
    assert fast_calls == []
    assert len(supported_calls) == 1
    assert supported_calls[0]["is_padding"] is short_pad

    # Larger shared mask is still sliced down to num_tokens and uses fast path.
    long_pad = torch.zeros((24,), dtype=torch.bool)
    fast_mod, fast_fb_calls = _fused_router_module(
        fallback_result, get_padding_mask=lambda _n: long_pad
    )
    patch_fused_topk_bias_router.apply_to_module(fast_mod)
    out2 = fast_mod.fused_topk_bias(
        _CudaTensorMetadata((12, 2048), torch.bfloat16),
        _CudaTensorMetadata((12, 384), torch.float32),
        "sqrtsoftplus",
        _CudaTensorMetadata((384,), torch.float32),
        6,
        True,
    )
    assert out2 == ("fast_w", "fast_idx")
    assert fast_fb_calls == []
    assert fast_calls[0]["is_padding"].shape == (12,)


@pytest.mark.parametrize(
    "num_tokens,available,attn_metadata",
    (
        (1024, True, _decode_dsv41_metadata(4, 1024)),
        (0, True, _decode_dsv41_metadata(0, 0)),
        (12, False, _decode_dsv41_metadata()),
        (12, True, None),
        (12, True, {}),
        (12, True, {"layer.0.sparse_mla": SimpleNamespace(block_table=object())}),
        (
            12,
            True,
            {
                "layer.0.swa": SimpleNamespace(
                    num_decodes=0, num_prefills=1, num_decode_tokens=0, num_prefill_tokens=12
                )
            },
        ),
        (
            12,
            True,
            {
                "layer.0.swa": SimpleNamespace(
                    num_decodes=2, num_prefills=1, num_decode_tokens=4, num_prefill_tokens=8
                )
            },
        ),
        (12, True, SimpleNamespace(is_prefill=True)),
        (12, True, SimpleNamespace(num_decodes=2, prefill=object())),
    ),
)
def test_fused_topk_bias_rejects_prefill_large_m_and_missing_phase(
    monkeypatch: pytest.MonkeyPatch,
    num_tokens: int,
    available: bool,
    attn_metadata: object,
) -> None:
    """F-004: Prefill / mixed / >256 / unmocked forward contexts fall back."""
    monkeypatch.delenv("HCU_VLLM_TOPK_384_K6", raising=False)
    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)
    _install_forward_context(
        monkeypatch, available=available, attn_metadata=attn_metadata
    )
    supported_calls, fast_calls = _install_fake_adapter_topk_384_k6(monkeypatch)
    fallback_result = object()
    module, fallback_calls = _fused_router_module(fallback_result)
    patch_fused_topk_bias_router.apply_to_module(module)

    out = module.fused_topk_bias(
        _CudaTensorMetadata((num_tokens, 2048), torch.bfloat16),
        _CudaTensorMetadata((num_tokens, 384), torch.float32),
        "sqrtsoftplus",
        _CudaTensorMetadata((384,), torch.float32),
        6,
        True,
    )
    assert out is fallback_result
    assert len(fallback_calls) == 1
    assert supported_calls == []
    assert fast_calls == []


def test_fused_topk_bias_accepts_decode_m256_boundary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """F-004: Decode-only M=256 takes the fast path."""
    monkeypatch.delenv("HCU_VLLM_TOPK_384_K6", raising=False)
    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)
    _install_forward_context(
        monkeypatch, available=True, attn_metadata=_decode_dsv41_metadata(8, 256)
    )
    _, fast_calls = _install_fake_adapter_topk_384_k6(monkeypatch)
    module, fallback_calls = _fused_router_module(object())
    patch_fused_topk_bias_router.apply_to_module(module)

    out = module.fused_topk_bias(
        _CudaTensorMetadata((256, 2048), torch.bfloat16),
        _CudaTensorMetadata((256, 384), torch.float32),
        "sqrtsoftplus",
        _CudaTensorMetadata((384,), torch.float32),
        6,
        True,
    )
    assert out == ("fast_w", "fast_idx")
    assert len(fast_calls) == 1
    assert fallback_calls == []


@pytest.mark.parametrize(
    "scoring_func,logit_dtype",
    (
        ("sigmoid", torch.float32),
        ("sqrtsoftplus", torch.bfloat16),
        ("sqrtsoftplus", torch.float16),
    ),
)
def test_fused_topk_bias_rejects_non_sqrtsoftplus_or_non_fp32(
    monkeypatch: pytest.MonkeyPatch,
    scoring_func: str,
    logit_dtype: torch.dtype,
) -> None:
    """F-006: sigmoid and non-FP32 logits fall back cleanly."""
    monkeypatch.delenv("HCU_VLLM_TOPK_384_K6", raising=False)
    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)
    _install_forward_context(
        monkeypatch, available=True, attn_metadata=_decode_dsv41_metadata()
    )
    supported_calls, fast_calls = _install_fake_adapter_topk_384_k6(monkeypatch)
    fallback_result = object()
    module, fallback_calls = _fused_router_module(fallback_result)
    patch_fused_topk_bias_router.apply_to_module(module)

    out = module.fused_topk_bias(
        _CudaTensorMetadata((12, 2048), torch.bfloat16),
        _CudaTensorMetadata((12, 384), logit_dtype),
        scoring_func,
        _CudaTensorMetadata((384,), torch.float32),
        6,
        True,
    )
    assert out is fallback_result
    assert len(fallback_calls) == 1
    assert supported_calls == []
    assert fast_calls == []


@pytest.mark.parametrize(
    "master_val,feature_val,expected_enabled",
    (
        (None, None, True),
        ("1", None, True),
        ("true", "1", True),
        ("", None, False),
        ("0", None, False),
        ("false", None, False),
        ("invalid", None, False),
        ("1", "0", False),
        ("1", "false", False),
        ("1", "", False),
    ),
)
def test_fused_topk_bias_env_switch_semantics(
    monkeypatch: pytest.MonkeyPatch,
    master_val: str | None,
    feature_val: str | None,
    expected_enabled: bool,
) -> None:
    """F-007: master switch uses henvs.optional_custom_op_enabled."""
    if master_val is None:
        monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)
    else:
        monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", master_val)
    if feature_val is None:
        monkeypatch.delenv("HCU_VLLM_TOPK_384_K6", raising=False)
    else:
        monkeypatch.setenv("HCU_VLLM_TOPK_384_K6", feature_val)

    _install_forward_context(
        monkeypatch, available=True, attn_metadata=_decode_dsv41_metadata()
    )
    _, fast_calls = _install_fake_adapter_topk_384_k6(monkeypatch)
    fallback_result = object()
    module, fallback_calls = _fused_router_module(fallback_result)
    patch_fused_topk_bias_router.apply_to_module(module)

    out = module.fused_topk_bias(
        _CudaTensorMetadata((12, 2048), torch.bfloat16),
        _CudaTensorMetadata((12, 384), torch.float32),
        "sqrtsoftplus",
        _CudaTensorMetadata((384,), torch.float32),
        6,
        True,
    )
    if expected_enabled:
        assert out == ("fast_w", "fast_idx")
        assert len(fast_calls) == 1
        assert fallback_calls == []
    else:
        assert out is fallback_result
        assert len(fallback_calls) == 1
        assert fast_calls == []
