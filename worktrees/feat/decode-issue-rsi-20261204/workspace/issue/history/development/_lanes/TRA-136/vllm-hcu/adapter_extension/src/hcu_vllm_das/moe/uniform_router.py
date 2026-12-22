# SPDX-License-Identifier: Apache-2.0
"""Bind only the CT Target's native uniform routing simulator."""
from functools import cache
from hashlib import sha256
from pathlib import Path

import torch

from ..adapter_api import optional_adapter_module


@cache
def _reviewed_backend():
    from vllm.model_executor.layers.fused_moe.router import routing_simulator_router as native

    # The gather and tie sort are implementation details of this PyTorch build.
    if torch.version.git_version != '3cee8bcd92d4dae495e5cc8a3082c0c6c558099b':
        return None
    try:
        digest = sha256(Path(native.__file__).read_bytes()).hexdigest()
    except (OSError, TypeError):
        return None
    if digest != '303f75d27cc256e886686281b0094190a1aae4d153f08839623ff6c63d71c9f4':
        return None
    return native


def bind_uniform_router(router):
    native = _reviewed_backend()
    if native is None or type(router) is not native.RoutingSimulatorRouter:
        return False
    original = router._compute_routing
    strategy = router._strategy
    if (getattr(original, '__func__', None) is not native.RoutingSimulatorRouter._compute_routing
            or type(strategy) is not native.DistributionBasedRouting
            or strategy.distribution != 'uniform' or router.top_k != 6):
        return False
    module = optional_adapter_module('hcu_adapter.kernels.uniform_router_triton')
    if not callable(getattr(module, 'finish', None)):
        return False

    def compute(hidden_states, router_logits, indices_type, *, input_ids=None):
        rows = hidden_states.shape[0]
        device = hidden_states.device
        if (router._strategy is strategy and strategy.distribution == 'uniform'
                and router.top_k == 6 and rows in (12, 18, 24, 30, 48)
                and router_logits.shape == (rows, 384) and router_logits.device == device
                and device.type == 'cuda' and torch.version.hip is not None
                and torch.cuda.get_device_properties(device).gcnArchName.split(':')[0] == 'gfx938'
                and indices_type in (None, torch.int64, torch.int32)
                and torch.get_default_dtype() == torch.float32
                and not torch.is_grad_enabled() and not torch.compiler.is_compiling()):
            scores = torch.rand(rows, 384, device=device)
            values, indices = torch.topk(scores, 6, sorted=False)
            return module.finish(values, indices, indices_type or torch.int64)
        return original(hidden_states, router_logits, indices_type, input_ids=input_ids)

    router._compute_routing = compute
    return True
