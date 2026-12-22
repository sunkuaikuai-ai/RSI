# SPDX-License-Identifier: Apache-2.0
"""Instance-owned Channel-FP8 router projection; native selection is unchanged."""
from types import MethodType

import torch

from ..adapter_api import optional_adapter_module
from ..environment import fp8_fusions_enabled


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


def bind_router(config, moe):
    """Bind at the existing owned decoder seam without changing Core classes."""
    if not fp8_fusions_enabled():
        return False
    p = config.parallel_config
    if (p.tensor_parallel_size != 1 or p.prefill_context_parallel_size != 1
            or p.decode_context_parallel_size != 1):
        return False
    gate = getattr(moe, 'gate', None)
    if getattr(gate, '_hcu_stagger_router_binding', None) is not None:
        return getattr(gate.forward, '__func__', None) is _forward
    if not _eligible(gate):
        return False
    module = optional_adapter_module('hcu_adapter.kernels.router_stagger_triton')
    if module is None:
        return False
    gate._hcu_stagger_router_binding = (gate.forward, module)
    gate.forward = MethodType(_forward, gate)
    return True


def bind_draft_router(config, moe):
    """Pair the CT draft gate with its own native bias router, before capture."""
    from vllm.model_executor.layers.fused_moe.router import fused_topk_bias_router as native

    if not bind_router(config, moe):
        return False
    router = getattr(getattr(moe, 'experts', None), 'router', None)
    if type(router) is not native.FusedTopKBiasRouter:
        return False
    original = router._compute_routing
    if getattr(original, '__func__', None) is not native.FusedTopKBiasRouter._compute_routing:
        return False
    module = optional_adapter_module('hcu_adapter.kernels.draft_router_triton')
    if not callable(getattr(module, 'vllm_top3', None)):
        return False

    def compute(hidden_states, router_logits, indices_type, *, input_ids=None):
        if (router.top_k == 3 and router.scoring_func == 'sqrtsoftplus' and router.renormalize
                and router._hash_indices_table is None and router.num_fused_shared_experts == 0
                and (router.bias_vl is None or input_ids is not None)
                and hidden_states.shape[0] == router_logits.shape[0]
                and hidden_states.device == router_logits.device):
            result = module.vllm_top3(
                router_logits, router.e_score_correction_bias, indices_type,
                router.routed_scaling_factor, native._get_padding_mask(router_logits.shape[0]),
                input_ids, router.bias_vl, router.image_sentinel_lo)
            if result is not None:
                return result
        return original(hidden_states, router_logits, indices_type, input_ids=input_ids)

    router._compute_routing = compute
    return True
