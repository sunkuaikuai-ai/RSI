# SPDX-License-Identifier: Apache-2.0
"""Opt-in LightOp routing for the owned V4.1 CT W4A8 DeepEP-LL target."""

from __future__ import annotations

import math
import os
from collections.abc import Callable
from dataclasses import dataclass
from types import MethodType

import torch
from vllm import envs
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import init_logger

from ..environment import custom_ops_enabled

SWITCH = "HCU_DSV41_DECODE_LIGHTOP_GATE"
BUCKETS = frozenset((6, 12, 18, 24, 30, 36, 42, 48, 60, 72, 84, 96,
                     108, 120, 144, 168, 192, 216, 240, 252))
_WARM_MEGA_STREAMS = set()
logger = init_logger(f"vllm.{__name__}")


def _mode():
    mode = os.environ.get(SWITCH, "0")
    if mode not in ("0", "1", "armed", "v41", "mega"):
        raise ValueError(f"{SWITCH} must be 0, 1, armed, v41 or mega")
    if mode == "0" or not custom_ops_enabled():
        return "0"
    return "v41" if mode == "1" else mode


def _live_mode(configured_mode):
    """RSIPod may replace this function body before an all-rank recapture."""
    return configured_mode


def _operator(mode):
    try:
        from lightop import moe, op
    except ImportError:
        return None
    if mode == "v41":
        name = "moe_fused_gate_sqrtsoftplus_v41_hcu"
        native_names = (name,)
    else:
        name = "bf16_mega_gate_hcu"
        native_names = (name, "_bf16_mega_gate_hcu")
    operator = getattr(moe, name, None)
    return operator if callable(operator) and all(
        callable(getattr(op, name, None)) for name in native_names
    ) else None


def _routing_contract(router):
    scale = router.routed_scaling_factor
    return (
        router.top_k == 6 and router.global_num_experts == 384
        and router.scoring_func == "sqrtsoftplus"
        and router._hash_indices_table is None and router.bias_vl is None
        and router.image_sentinel_lo == 0 and router.num_fused_shared_experts == 0
        and router.eplb_state is None and router.e_score_correction_bias is not None
        and math.isfinite(scale) and scale > 0
    )


def _eligible_input(x, bias, width):
    return (
        x.ndim == 2 and x.shape[0] in BUCKETS and x.shape[1] == width
        and x.device.type == "cuda" and x.is_contiguous()
        and x.data_ptr() % 32 == 0
        and bias.shape == (384,) and bias.dtype == torch.float32
        and bias.device == x.device and bias.is_contiguous()
        and bias.data_ptr() % 32 == 0
        and not torch.is_grad_enabled() and not torch.is_autocast_enabled("cuda")
    )


def _padding(x):
    if envs.VLLM_MOE_SKIP_PADDING and is_forward_context_available():
        mask = get_forward_context().is_padding
        if mask is not None:
            if (
                mask.ndim != 1 or mask.shape[0] < x.shape[0]
                or mask.dtype != torch.bool or mask.device != x.device
            ):
                raise RuntimeError("Decode routing padding must be a device bool mask for every row")
            return mask[:x.shape[0]]
    return None


@dataclass
class _Binding:
    mode: str
    operators: dict[str, Callable]
    gate: object
    runner: object
    project: Callable
    route: Callable

    def current_mode(self):
        mode = _live_mode(self.mode)
        if mode != "0" and mode not in self.operators:
            raise RuntimeError(f"LightOp Decode gate mode {mode!r} is not available on this worker")
        return mode


def _unbind(binding, router):
    if binding is not None:
        binding.gate.forward = binding.project
        router._compute_routing = binding.route
        del binding.gate._hcu_decode_lightop_gate
        del router._hcu_decode_lightop_gate


def _project(gate, x):
    binding = gate._hcu_decode_lightop_gate
    router = binding.runner.router
    if (
        binding.current_mode() == "mega"
        and not binding.runner.do_naive_dispatch_combine
        and _routing_contract(router)
        and x.dtype == torch.bfloat16
        and _eligible_input(x, router.e_score_correction_bias, 5120)
        and gate.weight.shape == (384, 5120) and gate.weight.dtype == x.dtype
        and gate.weight.device == x.device and gate.weight.is_contiguous()
        and gate.weight.data_ptr() % 16 == 0
    ):
        stream = torch.cuda.current_stream(x.device)
        if stream in _WARM_MEGA_STREAMS or not torch.cuda.is_current_stream_capturing():
            # Core forwards this exact tensor to the matching router on the
            # owned internal-LL path. No intermediates are stored on the module.
            return x, None
    return binding.project(x)


def _route(router, hidden_states, router_logits, indices_type, *, input_ids=None):
    binding = router._hcu_decode_lightop_gate
    mode = binding.current_mode()
    operator = binding.operators.get(mode)
    bias = router.e_score_correction_bias
    scale = router.routed_scaling_factor
    if mode == "mega" and operator is not None and router_logits is hidden_states:
        padding = _padding(hidden_states)
        ids, weights = operator(
            hidden_states, binding.gate.weight, 6, False, 0, scale, 0,
            bias=bias, renormalize=router.renormalize,
            mask=None if padding is None else ~padding,
        )
        # A cold stream reaches this point only outside capture.
        stream = torch.cuda.current_stream(hidden_states.device)
        if stream not in _WARM_MEGA_STREAMS:
            _WARM_MEGA_STREAMS.add(stream)
    elif (
        mode == "v41" and operator is not None and _routing_contract(router)
        and not binding.runner.do_naive_dispatch_combine
        and router_logits.dtype == torch.float32
        and router_logits.shape[0] == hidden_states.shape[0]
        and _eligible_input(router_logits, bias, 384)
    ):
        weights, ids = operator(
            router_logits, bias, 6, 0, router.renormalize, scale, True,
        )
        padding = _padding(router_logits)
        # The V4.1 count API represents a suffix. Core passes a row bitmap.
        if padding is not None:
            weights.masked_fill_(padding[:, None], 0)
            ids.masked_fill_(padding[:, None], -1)
    else:
        return binding.route(
            hidden_states, router_logits, indices_type, input_ids=input_ids,
        )
    # Core defaults to int32 when the prepare/finalize has no dtype override.
    return weights, ids.to(indices_type or torch.int32)


def bind_decode_gate(config, moe):
    """Attach to one target layer, or update its policy at a worker boundary."""
    mode = _mode()
    runner = getattr(moe, "experts", None)
    router = getattr(runner, "router", None)
    gate = getattr(moe, "gate", None)
    binding = getattr(router, "_hcu_decode_lightop_gate", None)
    if mode == "0":
        _unbind(binding, router)
        return False

    from vllm.model_executor.layers.fused_moe.router.fused_topk_bias_router import (
        FusedTopKBiasRouter,
    )
    from .router_stagger import _eligible, _forward as stagger_forward
    from ..quantization.ct_w4a8_method import HcuCTW4A8MoEMethod

    p = config.parallel_config
    kv = config.kv_transfer_config
    if (
        type(router) is not FusedTopKBiasRouter or not _routing_contract(router)
        or gate is None or runner.gate is not gate or not gate.return_bias
        or runner._fse_fuse_gate or runner.routed_input_transform is not None
        or runner.moe_config.is_sequence_parallel or runner.moe_config.hidden_dim != 5120
        or runner.moe_config.moe_parallel_config.all2all_backend != "deepep_low_latency"
        or type(runner.routed_experts.quant_method) is not HcuCTW4A8MoEMethod
        or (p.tensor_parallel_size, p.prefill_context_parallel_size,
            p.decode_context_parallel_size) != (1, 1, 1)
        or p.use_ubatching or p.enable_eplb or p.enable_elastic_ep
        or kv is None or not (kv.kv_role == "kv_consumer"
                             or kv.kv_connector == "DecodeBenchConnector")
        or envs.VLLM_BATCH_INVARIANT or torch.version.hip is None
        or config.lora_config is not None or config.compilation_config.mode != 0
    ):
        return False
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    if getattr(props, "gcnArchName", "").split(":", 1)[0] not in ("gfx936", "gfx938"):
        return False
    operators = {
        name: op for name in ("v41", "mega") if (op := _operator(name)) is not None
    }
    if (mode == "armed" and not operators) or (mode != "armed" and mode not in operators):
        _unbind(binding, router)
        logger.warning_once(f"{SWITCH}={mode}: LightOp operator unavailable; using stock routing")
        return False
    if binding is None:
        known_projection = _eligible(gate) or (
            getattr(gate.forward, "__func__", None) is stagger_forward
            and hasattr(gate, "_hcu_stagger_router_binding")
        )
        if (
            not known_projection
            or getattr(router._compute_routing, "__func__", None)
            is not FusedTopKBiasRouter._compute_routing
        ):
            return False
        binding = _Binding("0" if mode == "armed" else mode, operators, gate, runner,
                           gate.forward, router._compute_routing)
        gate._hcu_decode_lightop_gate = router._hcu_decode_lightop_gate = binding
        gate.forward = MethodType(_project, gate)
        router._compute_routing = MethodType(_route, router)
    else:
        binding.mode = "0" if mode == "armed" else mode
        binding.operators = operators
    logger.info_once(f"{SWITCH}={mode}: bound DSV4.1 CT W4A8 LL routing ({sorted(operators)})")
    return True
