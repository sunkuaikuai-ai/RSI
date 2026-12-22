# SPDX-License-Identifier: Apache-2.0
"""Owned public DeepEP prepare adapters; official classes remain unchanged."""
from __future__ import annotations
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version
import torch
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.model_executor.layers.fused_moe import modular_kernel as mk
from vllm.model_executor.layers.fused_moe.prepare_finalize.deepep_ht import DeepEPHTPrepareAndFinalize
from vllm.model_executor.layers.fused_moe.prepare_finalize.deepep_ll import DeepEPLLPrepareAndFinalize
from vllm.model_executor.layers.fused_moe.utils import (
    count_expert_num_tokens,
    moe_kernel_quantize_input,
    normalize_batched_scales_shape,
)
from vllm.v1.worker.ubatching import dbo_current_ubatch_id, dbo_enabled


_fixed_ht_batch_capacity: ContextVar[int | None] = ContextVar(
    "w4a8_fixed_ht_batch_capacity", default=None,
)


@lru_cache(maxsize=8)
def _pcp8_prefill_configs(device, num_nvl_bytes):
    import deep_ep

    try:
        if version("deep_ep") != "1.1.1+dtk2610.torch2130.2611211621.g70d2b2":
            return None
    except PackageNotFoundError:
        return None
    if deep_ep.Buffer.num_sms != 24:
        return None
    props = torch.cuda.get_device_properties(device)
    if (getattr(props, "gcnArchName", "").split(":")[0] != "gfx938"
            or props.multi_processor_count != 64):
        return None

    # Keep the provider's EP8 chunk presets and budget for BF16 combine.
    num_sms = 48
    try:
        dispatch = deep_ep.Config(num_sms, 6, 256, 6, 128)
        combine = deep_ep.Config(num_sms, 4, 256, 6, 128)
        needed = max(c.get_nvl_buffer_size_hint(5120 * 2, 8) for c in (dispatch, combine))
    except (RuntimeError, ValueError):
        return None
    return (dispatch, combine, num_sms // 2) if needed <= num_nvl_bytes else None


@contextmanager
def fixed_ht_batch_capacity(capacity):
    token = _fixed_ht_batch_capacity.set(capacity)
    try:
        yield
    finally:
        _fixed_ht_batch_capacity.reset(token)


class FixedHTExpertTokens(mk.ExpertTokensMetadata):
    """Receive routes and counts are indexed by the local physical expert."""


class FixedHTInt8ExpertTokens(FixedHTExpertTokens):
    """Padding rows have route IDs of -1 and an unspecified INT8 payload."""


def _check_quant(config):
    if config.quant_dtype != torch.int8 or not config.per_act_token_quant or config.block_shape is not None:
        raise ValueError('HCU CT W4A8 requires dynamic per-token INT8 preparation')


def _quantize_ht_rows(x):
    if x.shape[0] == 0:
        return x.to(torch.int8), torch.empty((0, 1), dtype=torch.float32, device=x.device)
    q, scale = moe_kernel_quantize_input(
        x, None, quant_dtype=torch.int8, per_act_token_quant=True, block_shape=None,
    )
    if scale.ndim == 1:
        scale = scale.unsqueeze(-1)
    return q, scale


def _check_ht_quantized(q, scale, shape, device):
    if (not isinstance(q, torch.Tensor) or not isinstance(scale, torch.Tensor)
            or q.dtype != torch.int8 or tuple(q.shape) != shape or q.device != device
            or scale.dtype != torch.float32 or scale.device != device
            or tuple(scale.shape) != (shape[0], 1)):
        raise RuntimeError('HCU HT requires INT8 data and one FP32 scale per token')


@lru_cache(maxsize=4)
def _pcp8_native_count_provider(dispatch, runtime_type):
    from base64 import urlsafe_b64encode
    from hashlib import file_digest
    from importlib.metadata import distribution
    from inspect import Parameter, signature
    from pathlib import Path

    try:
        from deep_ep import deep_ep_cpp

        if runtime_type is not deep_ep_cpp.Buffer:
            return False
        wheel = distribution('deep_ep')
        if wheel.version != '1.1.1+dtk2610.torch2130.2611211621.g70d2b2':
            return False
        flag = signature(dispatch).parameters.get('num_recv_tokens_per_expert_as_cuda')
        if flag is None or flag.kind not in (Parameter.POSITIONAL_OR_KEYWORD, Parameter.KEYWORD_ONLY):
            return False

        # Package metadata alone can survive a mounted replacement provider.
        files = {wheel.locate_file(file).resolve(): file.hash for file in wheel.files or ()}
        for filename in (dispatch.__code__.co_filename, deep_ep_cpp.__file__):
            path = Path(filename).resolve(strict=True)
            recorded = files.get(path)
            if recorded is None or recorded.mode != 'sha256':
                return False
            with path.open('rb') as stream:
                digest = file_digest(stream, 'sha256').digest()
            if urlsafe_b64encode(digest).decode('ascii').rstrip('=') != recorded.value:
                return False
    except (ImportError, AttributeError, OSError, TypeError, ValueError):
        return False
    return True


def _fixed_ht_native_counts_int32(counts):
    return counts.to(dtype=torch.int32)


class HcuCTHTPrepareAndFinalize(DeepEPHTPrepareAndFinalize):
    """DeepEP HT with per-token INT8 quantization and native combine."""

    def __init__(self, *args, fixed_receive_tokens=None, fixed_sender_int8=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.fixed_receive_tokens = fixed_receive_tokens
        self.fixed_sender_int8 = fixed_sender_int8
        self.prefill_configs = {}

    def _prefill_config(self):
        capacity = _fixed_ht_batch_capacity.get()
        if not self.prefill_configs or capacity is None or capacity < 4096:
            return None
        if is_forward_context_available() and "hcu_fixed_ht_replay_capacity" in get_forward_context().additional_kwargs:
            return None
        return self.prefill_configs.get(16384 if capacity >= 16384 else 4096)

    def _get_dispatch_config(self):
        config = self._prefill_config()
        return config[0] if config is not None else super()._get_dispatch_config()

    def _get_combine_config(self):
        if self.fixed_sender_int8 and self.num_dispatchers() == 8 and not dbo_enabled():
            handle = self.handles[dbo_current_ubatch_id()]
            if handle is not None:
                prefix = handle[2]
                paired = getattr(prefix, "_hcu_pcp8_prefill_combine", None)
                if paired is not None:
                    return self._pcp8_prefill_combine_config(prefix, paired)
        config = self._prefill_config()
        return config[1] if config is not None else super()._get_combine_config()

    def _pcp8_prefill_combine_config(self, prefix, paired):
        config, channels = paired
        if tuple(prefix.shape) != (8, channels):
            raise RuntimeError("DeepEP HT prefill returned an incompatible receive channel prefix")
        return config

    def _pcp8_prefill_config_pair(self, a1, capacity):
        if (not self.fixed_sender_int8 or self.num_dispatchers() != 8
                or capacity < 4096 or a1.size(1) != 5120
                or not is_forward_context_available()):
            return None
        context = get_forward_context()
        if (context.attn_metadata is None
                or "hcu_fixed_ht_replay_capacity" in context.additional_kwargs):
            return None
        return _pcp8_prefill_configs(a1.device.index, self.buffer.num_nvl_bytes)


    def prepare_async(self, a1, topk_weights, topk_ids, num_experts, expert_map,
                      apply_router_weight_on_input, quant_config, defer_input_quant=False):
        _check_quant(quant_config)
        if defer_input_quant:
            raise ValueError('HCU CT experts consume quantized inputs')
        batch_capacity = _fixed_ht_batch_capacity.get()
        if self.fixed_receive_tokens is None or batch_capacity is None:
            receiver = super().prepare_async(a1, topk_weights, topk_ids, num_experts,
                expert_map, apply_router_weight_on_input, quant_config, defer_input_quant=True)
        else:
            if not 0 < batch_capacity <= self.fixed_receive_tokens:
                raise ValueError("W4A8 DeepEP HT batch exceeds the profiled receive capacity")
            if is_forward_context_available():
                replay_capacity = get_forward_context().additional_kwargs.get("hcu_fixed_ht_replay_capacity")
                if replay_capacity is not None and replay_capacity > 0:
                    batch_capacity = min(batch_capacity, replay_capacity)
            receiver = self._dispatch_fixed(
                a1, topk_weights, topk_ids, num_experts, apply_router_weight_on_input,
                batch_capacity,
            )

        def receive():
            x, scale, meta, ids, weights = receiver()
            if isinstance(meta, FixedHTInt8ExpertTokens):
                return x, scale, meta, ids, weights
            q, scale = _quantize_ht_rows(x)
            _check_ht_quantized(q, scale, tuple(x.shape), x.device)
            return q, scale, meta, ids, weights
        return receive

    def _dispatch_fixed(self, a1, topk_weights, topk_ids, num_experts,
                        apply_router_weight_on_input, capacity):
        if dbo_enabled():
            raise RuntimeError("Fixed-capacity W4A8 DeepEP HT requires a single ubatch")
        if apply_router_weight_on_input:
            if topk_ids.size(1) != 1:
                raise ValueError("router weighting on input requires topk=1")
            a1 = a1 * topk_weights.to(a1.dtype)

        source_shape = tuple(a1.shape)
        receive_shape = (capacity, a1.size(1))
        device = a1.device
        sender_int8 = self.fixed_sender_int8
        payload = a1
        if sender_int8:
            q, scale = _quantize_ht_rows(a1)
            _check_ht_quantized(q, scale, source_shape, device)
            payload = (q.contiguous(), scale.contiguous())

        configs = self._pcp8_prefill_config_pair(a1, capacity)
        # Fixed receive capacity skips the host count read. Let DeepEP place
        # the communication dependency on the caller's stream for buffer reuse.
        per_rank, per_rdma, per_expert, to_rank, layout_event = (
            self.buffer.get_dispatch_layout(
                topk_idx=topk_ids, num_experts=num_experts, async_finish=False,
            )
        )
        dispatch = self.buffer.dispatch
        native_count_args = {}
        if (configs is not None and num_experts == 416 and topk_ids.size(1) == 6
                and device.type == 'cuda' and capacity * 6 <= 0x7fff_ffff
                and per_rdma is None):
            from deep_ep import Buffer

            if (type(self.buffer) is Buffer and getattr(self.buffer, 'group_size', None) == 8
                    and getattr(self.buffer, '_fused_scatter', False) is None
                    and getattr(dispatch, '__func__', None) is Buffer.dispatch
                    and _pcp8_native_count_provider(
                        Buffer.dispatch, type(getattr(self.buffer, 'runtime', None)))):
                native_count_args['num_recv_tokens_per_expert_as_cuda'] = True
        received, local_ids, weights, native_counts, handle, event = dispatch(
            x=payload,
            num_tokens_per_rank=per_rank,
            num_tokens_per_rdma_rank=per_rdma,
            is_token_in_rank=to_rank,
            num_tokens_per_expert=per_expert,
            topk_idx=topk_ids,
            topk_weights=topk_weights,
            expert_alignment=1,
            num_worst_tokens=capacity,
            config=configs[0] if configs is not None else self._get_dispatch_config(),
            previous_event=layout_event,
            async_finish=False,
            **native_count_args,
        )
        if handle is None:
            raise RuntimeError("Fixed-capacity DeepEP HT requires a combine handle")
        if configs is not None:
            # Pin the combine config to this dispatch's receive prefix.
            # Replay gets a fresh prefix and cannot inherit this selection.
            handle[2]._hcu_pcp8_prefill_combine = (configs[1], configs[2])
        self.handles[dbo_current_ubatch_id()] = handle

        if (native_count_args and isinstance(native_counts, torch.Tensor)
                and native_counts.dtype == torch.int64 and native_counts.device == device
                and isinstance(local_ids, torch.Tensor) and local_ids.device == device
                and native_counts.shape == (52,) and native_counts.is_contiguous()):
            # Dispatch allocates fresh route IDs. Keep metadata on that tensor
            # so RSI can restore existing receive closures with the same cells.
            local_ids._hcu_fixed_ht_native_expert_counts = native_counts

        def receive():
            if event.event is not None:
                event.current_stream_wait()
            if sender_int8:
                if not isinstance(received, tuple) or len(received) != 2:
                    raise RuntimeError("DeepEP HT did not return the INT8 payload and scales")
                x, scale = received
                _check_ht_quantized(x, scale, receive_shape, device)
            else:
                x = received
            shape = (capacity, topk_ids.size(1))
            if (tuple(x.shape) != receive_shape
                    or local_ids is None or tuple(local_ids.shape) != shape
                    or weights is None or tuple(weights.shape) != shape):
                raise RuntimeError("DeepEP HT returned an incompatible fixed receive layout")
            local_experts = num_experts // self.num_dispatchers()
            native_counts = getattr(local_ids, '_hcu_fixed_ht_native_expert_counts', None)
            if native_counts is not None:
                counts = _fixed_ht_native_counts_int32(native_counts)
            else:
                # The fixed path may have no counts. Padding route IDs are -1.
                counts = count_expert_num_tokens(local_ids, local_experts, None)
            if sender_int8:
                return x, scale, FixedHTInt8ExpertTokens(counts, None), local_ids, weights
            # DeepEP does not initialize the payload in unused receive
            # rows. Give the per-token quantizer defined input there.
            x.masked_fill_((local_ids == -1).all(dim=1, keepdim=True), 0)
            return x, None, FixedHTExpertTokens(counts, None), local_ids, weights

        return receive


class HcuCTLLPrepareAndFinalize(DeepEPLLPrepareAndFinalize):
    """Inherit native constructor/finalize; speak the actual HCU INT8 wire ABI."""
    use_int8_dispatch = True

    def __init__(self, *args, reset_before_dispatch=False,
                 preserve_agrs_quantization=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.reset_before_dispatch = reset_before_dispatch
        self.preserve_agrs_quantization = preserve_agrs_quantization

    def prepare_async(self, a1, topk_weights, topk_ids, num_experts, expert_map,
                      apply_router_weight_on_input, quant_config, defer_input_quant=False):
        _check_quant(quant_config)
        if defer_input_quant or self.use_fp8_dispatch or self.use_ue8m0_dispatch:
            raise ValueError('HCU W4A8 LL requires explicit INT8-only dispatch')
        if a1.ndim != 2 or a1.dtype != torch.bfloat16 or a1.shape[1] not in self.SUPPORTED_HIDDEN_SIZES:
            raise ValueError('HCU LL requires an admitted BF16 hidden size')
        if a1.shape[0] > self.max_tokens_per_rank:
            raise ValueError('HCU LL input exceeds checked token capacity')
        if self.preserve_agrs_quantization and (
                num_experts != 128 or a1.shape[1] != 5120
                or self.num_dispatchers() <= 1
                or num_experts % self.num_dispatchers()):
            raise ValueError('W4A8 BF16 wire is reserved for the admitted draft geometry')
        # v0.33 core routers emit int32 topk_ids; the legacy v0.29 plugin
        # path used int64. Accept both, reject anything else.
        if (topk_ids.dtype not in (torch.int32, torch.int64)
                or topk_weights.dtype != torch.float32
                or topk_ids.shape != topk_weights.shape
                or topk_ids.shape[0] != a1.shape[0]):
            raise ValueError('HCU LL routing IDs/weights have incompatible shape or dtype')
        weights = topk_weights
        if apply_router_weight_on_input:
            if topk_ids.shape[1] != 1:
                raise ValueError('router weighting on input requires topk=1')
            a1 = a1 * topk_weights.to(a1.dtype)
            weights = torch.ones_like(topk_weights)
        ids = topk_ids if self.global_to_physical is None else self.global_to_physical[topk_ids]
        if self.reset_before_dispatch:
            # Emit even when the previous Python call used the same layout:
            # graph replay may transition between different captured layouts.
            self.buffer.clean_low_latency_buffer(
                self.max_tokens_per_rank, a1.shape[1], num_experts,
                quant_group_size=0, num_topk=ids.shape[1])
        received, counts, handle, _, hook = self.buffer.low_latency_dispatch(
            a1, ids, weights, self.max_tokens_per_rank, num_experts,
            quant_type=0 if self.preserve_agrs_quantization else 1,
            quant_group_size=0, fp8_round_scale=False,
            async_finish=False, return_recv_hook=True)
        if not callable(hook) or handle is None:
            raise RuntimeError('HCU LL did not return a handle and recv hook')
        expected_e = num_experts // self.num_dispatchers()
        expected_t = self.max_tokens_per_rank * self.num_dispatchers()
        if self.preserve_agrs_quantization:
            if (not isinstance(received, torch.Tensor) or received.dtype != torch.bfloat16
                    or received.device != a1.device
                    or tuple(received.shape) != (expected_e, expected_t, 5120)
                    or counts.dtype != torch.int32 or counts.device != a1.device
                    or tuple(counts.shape) != (expected_e,)):
                raise RuntimeError('HCU draft BF16 receive layout disagrees with EP capacity')
            self.handles[dbo_current_ubatch_id()] = handle
            def receive():
                # The modular kernel calls this only after the native recv
                # hook. Reuse the public AG/RS quantizer and retain device counts.
                from hcu_vllm_das.dspark_ll_quant import quantize_receiver
                q, scale = quantize_receiver(received, counts)
                return q, scale, mk.ExpertTokensMetadata(counts, None), None, None
            return hook, receive
        if not isinstance(received, tuple) or len(received) != 2:
            raise RuntimeError('HCU LL did not return quantized data')
        q, scale = received
        if q.dtype != torch.int8 or tuple(q.shape) != (expected_e, expected_t, a1.shape[1]) or q.device != a1.device:
            raise RuntimeError('HCU LL INT8 receive layout disagrees with EP capacity')
        scale = normalize_batched_scales_shape(scale, expected_e)
        if scale.dtype != torch.float32 or tuple(scale.shape) != (expected_e, expected_t, 1) or scale.device != q.device:
            raise RuntimeError('HCU LL requires FP32 batched per-token scales')
        if counts.dtype != torch.int32 or tuple(counts.shape) != (expected_e,) or counts.device != q.device:
            raise RuntimeError('HCU LL expert counts have incompatible layout')
        self.handles[dbo_current_ubatch_id()] = handle
        return hook, lambda: (q, scale, mk.ExpertTokensMetadata(counts, None), None, None)
