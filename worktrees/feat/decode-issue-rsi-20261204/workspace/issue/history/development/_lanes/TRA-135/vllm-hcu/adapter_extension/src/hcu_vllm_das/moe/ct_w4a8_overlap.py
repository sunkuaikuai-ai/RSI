# SPDX-License-Identifier: Apache-2.0
"""Stream scheduling for DSV4.1 CT W4A8 DeepEP LL."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version
import logging
import os
import sys

import torch


_active = ContextVar("hcu_ct_ll_forward", default=None)
_logger = logging.getLogger("vllm." + __name__)

# Wheel version -> audited maximum local experts. Entries also require
# matching legacy dispatch/combine source indices and concurrent target/draft
# LL Buffer lifetimes. The local DeepEP reference cannot qualify.
_VERIFIED_LEGACY_SBO_WHEELS: dict[str, int] = {}


def shared_mode():
    mode = os.environ.get("HCU_DSV41_LL_SHARED_OVERLAP", "off").strip().lower()
    if mode not in ("off", "dispatch", "aux", "after_router"):
        raise ValueError("HCU_DSV41_LL_SHARED_OVERLAP must be off, dispatch, aux or after_router")
    return mode


@lru_cache(maxsize=None)
def sbo_enabled_for(local_experts):
    enabled = os.environ.get("HCU_DSV41_LL_SBO", "0").strip()
    if enabled not in ("0", "1"):
        raise ValueError("HCU_DSV41_LL_SBO must be 0 or 1")
    if enabled == "0":
        return False
    try:
        build = version("deep_ep")
    except PackageNotFoundError:
        build = "unknown"
    maximum = _VERIFIED_LEGACY_SBO_WHEELS.get(build)
    if maximum is None:
        _logger.warning(
            "DSV4.1 LL-SBO disabled: legacy IPC with %d local experts is "
            "unverified for DeepEP %s", local_experts, build,
        )
        return False
    if local_experts > maximum:
        _logger.warning(
            "DSV4.1 LL-SBO disabled: %d local experts exceed the source-verified "
            "DeepEP combine_sbo limit of %d", local_experts, maximum,
        )
        return False
    return True


@lru_cache(maxsize=None)
def _communication_stream(device):
    return torch.cuda.Stream(device=device)


class StreamBranch:
    """Reusable events for a branch that joins its caller in the same forward."""

    def __init__(self, stream):
        self.stream = stream
        self.ready = torch.cuda.Event()
        self.done = torch.cuda.Event()

    def fork(self, main):
        self.ready.record(main)

    def finish(self):
        self.done.record(self.stream)

    def join(self, main):
        self.done.wait(main)


class DownCombine:
    def __init__(self, device, experts, capacity):
        self.num_sms = int(os.environ.get("HCU_DSV41_LL_SBO_NUM_SMS", "3"))
        if not 0 < self.num_sms < torch.cuda.get_device_properties(device).multi_processor_count:
            raise ValueError("HCU_DSV41_LL_SBO_NUM_SMS must leave at least one CU for GEMM")
        self.branch = StreamBranch(_communication_stream(device))
        self.signal = torch.empty(
            (experts * ((capacity + 63) // 64),), device=device, dtype=torch.int32,
        )


def active_forward():
    return _active.get()


def _after_router_shared(compute, shared_input):
    if shared_input is not None and shared_input.shape[0] == 48:
        # An installed scaled-mm bridge is already loaded before graph capture.
        bridge = sys.modules.get("hcu_adapter.bridges.vllm_scaled_mm")
        scope = getattr(bridge, "overlap_ll_shared_gemm", None)
        if scope is not None:
            with scope():
                return compute(shared_input)
    return compute(shared_input)


def apply_ll_overlap(kernel, kwargs):
    prepare = kernel.prepare_finalize
    shared = kwargs["shared_experts"]
    shared_input = kwargs["shared_experts_input"]
    branch = getattr(shared, "_hcu_ct_dispatch_branch", None)
    launch = None
    mode = shared_mode()
    if branch is not None and mode in ("dispatch", "after_router"):
        from vllm.model_executor.layers.fused_moe.runner.shared_experts import SharedExpertsOrder
        from vllm.v1.worker.ubatching import dbo_enabled

        if (not dbo_enabled()
                and shared._determine_shared_experts_order(shared_input)
                == SharedExpertsOrder.MK_INTERNAL_OVERLAPPED):
            compute = getattr(shared, "_run_layer", shared._layer)
            if mode == "after_router":
                launch = (branch, lambda: _after_router_shared(compute, shared_input))
            else:
                launch = (branch, lambda: compute(shared_input))
            kwargs["shared_experts"] = None

    if launch is None and getattr(prepare, "sbo", None) is None:
        return kernel.apply(**kwargs)

    main = torch.cuda.current_stream(kwargs["hidden_states"].device)
    forward = LLForward(prepare, main, launch)
    with forward.scope():
        if launch is not None and mode == "after_router":
            # Route IDs and weights are ready on main when CT receives this call.
            forward.launch_shared()
        output = kernel.apply(**kwargs)
    if launch is not None:
        if forward.shared_output is None or shared._output[shared._output_idx] is not None:
            raise RuntimeError("DSV4.1 LL shared output slot disagrees with dispatch scheduling")
        shared._output[shared._output_idx] = forward.shared_output
    return output


class LLForward:
    """Carry each dispatch's routing tensors and split-phase combine through MK."""

    def __init__(self, prepare, main, shared=None):
        self.prepare = prepare
        self.main = main
        self.shared = shared
        self.shared_output = None
        self._shared_pending = False
        self._combine_recv = None
        self._layout = None
        self.route = None

    @contextmanager
    def scope(self):
        if _active.get() is not None:
            raise RuntimeError("DSV4.1 LL overlap requires a non-reentrant forward")
        token = _active.set(self)
        try:
            yield
        finally:
            try:
                self.finish_combine()
            finally:
                try:
                    if self._shared_pending:
                        self.shared[0].join(self.main)
                finally:
                    _active.reset(token)

    def launch_shared(self):
        branch, compute = self.shared
        branch.fork(self.main)
        with torch.cuda.stream(branch.stream):
            branch.ready.wait(branch.stream)
            try:
                self.shared_output = compute()
            finally:
                branch.finish()
                self._shared_pending = True

    def down(self, gemm, inputs, weights, output, counts, hint, **kwargs):
        sbo = self.prepare.sbo
        if self.route is None or counts is not self.route[3]:
            raise RuntimeError("LL-SBO needs the device counts from the matching dispatch")
        sbo.signal.zero_()
        # The side stream can start as soon as activation, dispatch metadata
        # and the zero fill are ready. Submit GEMM first to obtain the actual
        # host launch metadata, with no edge from its completion to send.
        sbo.branch.fork(self.main)
        block_m, threshold = gemm(
            inputs, weights, output, counts, hint, enable_overlap=True,
            signal=sbo.signal, **kwargs,
        )
        if (type(block_m) is not int or block_m != 64
                or type(threshold) is not int or threshold <= 0):
            raise RuntimeError("Unsupported DeepGEMM W4A8 LL-SBO signal layout")
        self._layout = (output, block_m, threshold)

    def start_combine(self, output, fused_expert_output):
        if self._layout is None or self._layout[0] is not fused_expert_output:
            raise RuntimeError("LL-SBO finalize did not receive the Down GEMM output")
        _, block_m, threshold = self._layout
        ids, weights, handle, counts = self.route
        sbo = self.prepare.sbo
        branch = sbo.branch
        with torch.cuda.stream(branch.stream):
            branch.ready.wait(branch.stream)
            try:
                _, _, recv = self.prepare.buffer.low_latency_combine(
                    fused_expert_output, ids, weights, handle, packed_recv_count=counts,
                    comp_signal=sbo.signal, block_m=block_m, threshold=threshold,
                    num_sms=sbo.num_sms, zero_copy=False, async_finish=False,
                    return_recv_hook=True, out=output,
                )
                if not callable(recv):
                    raise RuntimeError("DeepEP LL-SBO did not return a receive hook")
            except BaseException:
                branch.finish()
                branch.join(self.main)
                raise
        self._combine_recv = recv
        return self.finish_combine, lambda: None

    def finish_combine(self):
        if self._combine_recv is None:
            return
        recv, self._combine_recv = self._combine_recv, None
        branch = self.prepare.sbo.branch
        try:
            with torch.cuda.stream(branch.stream):
                try:
                    recv()
                finally:
                    branch.finish()
        finally:
            branch.join(self.main)


def bind_shared_overlap(model):
    """Bind the native runner's early launch on the loaded target instances."""
    if shared_mode() == "off":
        return

    from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner
    from vllm.model_executor.layers.fused_moe.runner.shared_experts import SharedExpertsOrder
    from vllm.models.deepseek_v4.amd.model import DeepseekV4MLP

    from ..quantization.ct_w4a8_method import HcuCTW4A8MoEMethod

    for runner in model.modules():
        if not isinstance(runner, MoERunner):
            continue
        method = runner.routed_experts.quant_method
        if (not isinstance(method, HcuCTW4A8MoEMethod)
                or method._backend != "deepep_low_latency"
                or method.moe.num_experts != 384):
            continue
        shared = runner.shared_experts
        if (shared is None or shared.enable_dbo or shared._stream is None
                or hasattr(shared, "_hcu_ct_dispatch_branch")):
            continue
        layer = shared._layer
        if (type(layer) is not DeepseekV4MLP
                or layer.down_proj.reduce_results
                or getattr(layer, "shard_sequence_parallel", False)
                or any(proj.tp_size != 1 for proj in (layer.gate_up_proj, layer.down_proj))):
            continue
        shared._hcu_ct_dispatch_branch = StreamBranch(shared._stream)
        if callable(getattr(shared, "maybe_forward_async", None)):
            _bind_aux_order(shared, SharedExpertsOrder)


def _bind_aux_order(shared, order):
    original = shared._determine_shared_experts_order

    def determine(hidden_states):
        selected = original(hidden_states)
        if selected == order.MK_INTERNAL_OVERLAPPED and shared_mode() == "aux":
            return order.MULTI_STREAM_OVERLAPPED
        return selected

    shared._determine_shared_experts_order = determine
