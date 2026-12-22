# SPDX-License-Identifier: Apache-2.0
"""Instance-owned router GEMM and 384-expert Top-6 binding; native fallback preserved."""
from types import MethodType

import torch

from ..adapter_api import optional_adapter_module
from ..environment import _flag, fp8_fusions_enabled

_TOPK_384_K6_SWITCH = "HCU_VLLM_TOPK_384_K6"


def topk_384_k6_enabled() -> bool:
    """Enable 384-expert single-wave Top-6 by default when custom ops are on."""
    return fp8_fusions_enabled() and _flag(_TOPK_384_K6_SWITCH, default=True)


def _eligible(gate):
    from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear

    if type(gate) is not GateLinear:
        return False
    expected = getattr(GateLinear, '_vllm_hcu_original_forward', GateLinear.forward)
    current = GateLinear.forward
    known_forward = (current is expected or (
        getattr(current, '_vllm_hcu_nn_layout_wrapper', False)
        and getattr(current, '__wrapped__', None) is expected))
    return (known_forward and getattr(gate.forward, '__func__', None) is current
            and gate.is_unquantized and gate.allow_cublas_router_gemm
            and not gate.is_gfx950 and gate.bias is None
            and gate.out_dtype == torch.float32
            and not getattr(gate, '_vllm_hcu_deepseek_v4_gate', False)
            and not any(getattr(gate, name, False) for name in (
                'allow_ll_bf16_gemm', 'allow_fp32_router_gemm',
                'allow_ll_fp32w_gemm', 'allow_bf16x3_router_gemm',
                'allow_rocm_bf16x3_router_gemm')))


def _forward(gate, x):
    original, module = gate._hcu_stagger_router_binding
    # Re-evaluate mutable output / backend policy and tensor metadata. A new
    # weight allocation or an in-place checkpoint reload reads live weights.
    if (_eligible_bound(gate) and module.supported(x, gate.weight)):
        return gate._return(module.project(x, gate.weight))
    return original(x)


def _eligible_bound(gate):
    return (gate.is_unquantized and gate.allow_cublas_router_gemm
            and gate.bias is None and gate.out_dtype == torch.float32
            and not gate.is_gfx950
            and not getattr(gate, '_vllm_hcu_deepseek_v4_gate', False)
            and not any(getattr(gate, name, False) for name in (
                'allow_ll_bf16_gemm', 'allow_fp32_router_gemm',
                'allow_ll_fp32w_gemm', 'allow_bf16x3_router_gemm',
                'allow_rocm_bf16x3_router_gemm')))


def _get_padding_mask(num_tokens: int):
    import vllm.envs as envs
    from vllm.forward_context import (
        get_forward_context,
        is_forward_context_available,
    )

    if envs.VLLM_MOE_SKIP_PADDING and is_forward_context_available():
        is_padding = get_forward_context().is_padding
        if is_padding is not None and is_padding.shape[0] >= num_tokens:
            return is_padding[:num_tokens]
    return None


def _eligible_topk_router(router) -> bool:
    from vllm.model_executor.layers.fused_moe.router.fused_topk_bias_router import (
        FusedTopKBiasRouter,
    )

    if type(router) is not FusedTopKBiasRouter:
        return False
    expected = FusedTopKBiasRouter._compute_routing
    if getattr(router._compute_routing, '__func__', None) is not expected:
        return False
    return (
        router.global_num_experts == 384
        and router.top_k == 6
        and router.scoring_func in ('sigmoid', 'sqrtsoftplus')
        and router._hash_indices_table is None
    )


def _compute_routing_384_k6(
    router,
    hidden_states: torch.Tensor,
    router_logits: torch.Tensor,
    indices_type: torch.dtype | None,
    *,
    input_ids: torch.Tensor | None = None,
):
    original, module = router._hcu_topk_384_k6_binding
    bias = (
        router.e_score_correction_bias.data
        if router.e_score_correction_bias is not None
        else None
    )
    bias_vl = router.bias_vl.data if router.bias_vl is not None else None
    is_padding = _get_padding_mask(router_logits.shape[0])
    if (
        topk_384_k6_enabled()
        and router._hash_indices_table is None
        and module.supported_topk_384_k6(
            router_logits,
            bias,
            scoring_func=router.scoring_func,
            topk=router.top_k,
            renormalize=router.renormalize,
            routed_scaling_factor=router.routed_scaling_factor,
            indices_dtype=indices_type,
            is_padding=is_padding,
            input_ids=input_ids,
            bias_vl=bias_vl,
            image_sentinel_lo=router.image_sentinel_lo,
        )
    ):
        topk_weights, topk_ids = module.fused_topk_bias_384_k6(
            router_logits,
            bias,
            scoring_func=router.scoring_func,
            topk=router.top_k,
            renormalize=router.renormalize,
            routed_scaling_factor=router.routed_scaling_factor,
            indices_dtype=indices_type,
            is_padding=is_padding,
            input_ids=input_ids,
            bias_vl=bias_vl,
            image_sentinel_lo=router.image_sentinel_lo,
        )
        if router.num_fused_shared_experts > 0:
            m = topk_ids.shape[0]
            n = router.num_fused_shared_experts
            base = router.global_num_experts
            shared_ids = torch.arange(
                base, base + n, dtype=topk_ids.dtype, device=topk_ids.device
            ).expand(m, n)
            shared_w = torch.full(
                (m, n),
                router.shared_expert_weight,
                dtype=topk_weights.dtype,
                device=topk_weights.device,
            )
            topk_ids = torch.cat([topk_ids, shared_ids], dim=-1)
            topk_weights = torch.cat([topk_weights, shared_w], dim=-1)
        return topk_weights, topk_ids
    return original(hidden_states, router_logits, indices_type, input_ids=input_ids)


def bind_topk_router(config, moe) -> bool:
    """Bind single-wave 384-expert Top-6 on eligible FusedTopKBiasRouter instances."""
    if not topk_384_k6_enabled():
        return False
    p = config.parallel_config
    if (p.tensor_parallel_size != 1 or p.prefill_context_parallel_size != 1
            or p.decode_context_parallel_size != 1):
        return False
    experts = getattr(moe, 'experts', None)
    router = getattr(experts, 'router', None)
    if router is None:
        return False
    if getattr(router, '_hcu_topk_384_k6_binding', None) is not None:
        return getattr(router._compute_routing, '__func__', None) is _compute_routing_384_k6
    if not _eligible_topk_router(router):
        return False
    module = optional_adapter_module('hcu_adapter.kernels.fused_topk_bias_384_triton')
    if module is None:
        return False
    router._hcu_topk_384_k6_binding = (router._compute_routing, module)
    router._compute_routing = MethodType(_compute_routing_384_k6, router)
    return True


def bind_router(config, moe):
    """Bind at the existing owned decoder seam without changing Core classes."""
    if not fp8_fusions_enabled():
        return False
    p = config.parallel_config
    if (p.tensor_parallel_size != 1 or p.prefill_context_parallel_size != 1
            or p.decode_context_parallel_size != 1):
        return False
    gate = getattr(moe, 'gate', None)
    gate_bound = False
    if getattr(gate, '_hcu_stagger_router_binding', None) is not None:
        gate_bound = getattr(gate.forward, '__func__', None) is _forward
    elif _eligible(gate):
        module = optional_adapter_module('hcu_adapter.kernels.router_stagger_triton')
        if module is not None:
            gate._hcu_stagger_router_binding = (gate.forward, module)
            gate.forward = MethodType(_forward, gate)
            gate_bound = True
    topk_bound = bind_topk_router(config, moe)
    return gate_bound or topk_bound
