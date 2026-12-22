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


def _tra82_state(context=ContextVar('tra82_aa_step', default=None)):
    return context


def _tra82_step(runner, scheduler, capacity, dummy_run, is_profile):
    if (capacity is None or dummy_run or is_profile or not _tra82_execution_scope(runner)
            or runner.pcp_manager.pcp_world_size != 8):
        return None
    return {'runner': runner, 'scheduler': scheduler, 'ordinal': 0}


def _tra82_execution_scope(runner):
    from vllm.distributed import get_ep_group

    # This is an execution-scope invariant, shared before any fixed dispatch.
    config = runner.vllm_config
    parallel = config.parallel_config
    return (config.model_config.enforce_eager and parallel.data_parallel_size == 1
            and parallel.tensor_parallel_size == parallel.pipeline_parallel_size == 1
            and parallel.decode_context_parallel_size == 1
            and get_ep_group().world_size == 8)


def _tra82_batch(step):
    from hashlib import sha256

    if 'batch' not in step:
        batch = step['runner'].pcp_manager.global_batch
        scheduler = step['scheduler']
        request_ids = batch.req_ids[:batch.num_reqs]
        scheduled = batch.num_scheduled_tokens[:batch.num_reqs].tolist()
        lengths = batch.prefill_len_np[:batch.num_reqs].tolist()
        computed = batch.num_computed_prefill_tokens_np[:batch.num_reqs].tolist()
        key = (tuple(zip(request_ids, scheduled, lengths, computed)), batch.num_tokens)
        step['batch'] = (sha256(repr(key).encode()).hexdigest(), batch, lengths, computed)
        step['pure'] = (bool(request_ids) and not scheduler.scheduled_spec_decode_tokens
                        and batch.num_tokens == scheduler.total_num_scheduled_tokens
                        and batch.is_prefilling_np[:batch.num_reqs].all()
                        and all(0 < count <= length - done for count, length, done
                                in zip(scheduled, lengths, computed)))
    return step['batch']


def _tra82_provider(buffer, device, cache={}):
    """Fingerprint loaded code plus the already-allocated native NVL span."""
    import os
    from hashlib import file_digest
    from pathlib import Path
    import deep_ep.buffer as provider

    key = (buffer, device)
    if key not in cache:
        try:
            package = Path(provider.__file__).resolve().parent
            code = provider.Buffer.combine_gather.__code__
            native = Path(provider.deep_ep_cpp.__file__).resolve(strict=True)
            original_env = dict(entry.partition(b'=')[::2]
                                for entry in Path('/proc/self/environ').read_bytes().split(b'\0'))
            # The pinned constructor takes normal_mnnvl directly from this process
            # startup setting and the retained launch does not modify it.
            legacy = all(original_env.get(name.encode(), b'') in (b'', b'0')
                         and os.environ.get(name, '') in ('', '0')
                         for name in ('DEEP_EP_NORMAL_MNVL', 'ROCSHMEM_IPC_MNVL'))
            digest = []
            for path in (package / 'buffer.py', native):
                with path.open('rb') as source:
                    digest.append(file_digest(source, 'sha256').hexdigest())
            compatible = (
                version('deep_ep') == '1.1.1+dtk2610.torch2130.2611211621.g70d2b2'
                and version('vllm') == '0.33.0+dtk2610.torch2130.2611101131.g7364da'
                and Path(code.co_filename).resolve() == package / 'buffer.py'
                and native.parent == package
                and digest == [
                    '7aba0a04d7fe4960b6a952c5a8db880cbbb369ad9d6297e571bffe856fa57124',
                    '693f08640ee9c09c4e80bebe7849f753ea1ac0f4fa41638388d14b2acef7608a',
                ]
                and type(buffer) is provider.Buffer
                and legacy and buffer.group_size == 8 and not buffer.low_latency_mode
                and buffer.num_rdma_bytes == 0 and not buffer.enable_shrink
                and buffer.runtime.is_available() and buffer.runtime.get_num_rdma_ranks() == 1
                and buffer.runtime.get_local_device_id() == device.index)
            if not compatible:
                cache[key] = (0, 'provider_or_legacy_nvl')
            else:
                # Native from_blob constructs a view and allocates no device storage.
                nvl = buffer.runtime.get_local_buffer_tensor(torch.uint8, 0, False)
                size = nvl.numel() if (nvl.device == device and nvl.data_ptr() % 16 == 0
                                       and nvl.numel() == buffer.num_nvl_bytes) else 0
                cache[key] = (size, 'nvl_extent' if not size else None)
        except (OSError, AttributeError, TypeError, ValueError, RuntimeError, PackageNotFoundError):
            cache[key] = (0, 'provider_probe')
    return cache[key]


def _tra82_packed(tensor, shape, dtype, device):
    return (isinstance(tensor, torch.Tensor) and tensor.shape == shape and tensor.dtype == dtype
            and tensor.device == device and tensor.is_contiguous()
            and tensor.stride() == ((shape[1], 1) if len(shape) == 2 else (1,))
            and tensor.data_ptr() % max(4, tensor.element_size()) == 0)


def _tra82_scratch(owner, handle, configs, rows, sender, output, down, inverse, ids, weights,
                   stock_gather, shadow, group):
    from vllm.config import CUDAGraphMode

    device = down.device
    if (configs is None or not stock_gather or not down.is_cuda or dbo_enabled()
            or torch.cuda.is_current_stream_capturing() or not is_forward_context_available()):
        return None, 'stock_scope', 0
    context = get_forward_context()
    if (context.attn_metadata is None or context.cudagraph_runtime_mode != CUDAGraphMode.NONE
            or 'hcu_fixed_ht_replay_capacity' in context.additional_kwargs):
        return None, 'forward_context', 0
    buffer = owner.buffer
    nvl_bytes, reason = _tra82_provider(buffer, device)
    slot_limit = min(26214, nvl_bytes // (8 * 5120 * 2))
    # The exact host code keeps the stock ring size check even in fused mode.
    ring_bytes = 24 * 8 * (2 * 4 + 256 * (5120 * 2 + 4))
    if (reason or nvl_bytes < ring_bytes or not 0 < sender <= slot_limit
            or buffer.group is not group or buffer.rank != group.rank()
            or getattr(buffer, '_fused_gather', None) is not None):
        return None, reason or 'nvl_capacity_or_owner', slot_limit
    if not isinstance(handle, tuple) or len(handle) != 6:
        return None, 'handle', slot_limit
    rank_prefix, send_prefix, recv_prefix, src_idx, mask, head = handle
    if (getattr(recv_prefix, '_hcu_pcp8_prefill_combine', None) != (configs[1], 24)
            or configs[2] != 24 or owner.handles[dbo_current_ubatch_id()] is not handle
            or not _tra82_packed(rank_prefix, (8, 8), torch.int32, device)
            or not _tra82_packed(send_prefix, (8, 24), torch.int32, device)
            or not _tra82_packed(recv_prefix, (8, 24), torch.int32, device)
            or not _tra82_packed(src_idx, (rows,), torch.int32, device)
            or not isinstance(mask, torch.Tensor) or mask.shape != (sender, 8)
            or mask.dtype != torch.bool or mask.device != device
            or not _tra82_packed(head, (sender, 8), torch.int32, device)):
        return None, 'handle_layout', slot_limit
    if (not _tra82_packed(output, (rows, 5120), torch.bfloat16, device)
            or not _tra82_packed(down, (down.size(0), 5120), torch.bfloat16, device)
            or down.size(0) == 0 or down.data_ptr() % 16 or output.data_ptr() % 16
            or not _tra82_packed(inverse, (rows, 6), torch.int32, device)
            or not _tra82_packed(ids, (rows, 6), torch.int64, device)
            or not _tra82_packed(weights, (rows, 6), torch.float32, device)):
        return None, 'operand_layout', slot_limit
    out = output[:sender]
    tail = output[sender:]
    if sender > rows or (shadow and tail.numel() * 2 < sender * 8 * 4):
        return None, 'scratch_extent', slot_limit
    # The fused destination (including the optional shadow head) must be
    # disjoint from every native input even if Core changes workspace aliasing.
    first = output.data_ptr()
    last = first + output.numel() * 2
    for tensor in (down, inverse, ids, weights, rank_prefix, recv_prefix, src_idx, head):
        ptr = tensor.data_ptr()
        if first < ptr + tensor.numel() * tensor.element_size() and ptr < last:
            return None, 'scratch_overlap', slot_limit
    clone = tail.view(torch.int32).view(-1)[:sender * 8].view(sender, 8) if shadow else None
    return (out, clone, nvl_bytes), None, slot_limit


def _tra82_vote(group, allowed, batch_id, ordinal, phase, nvl_bytes, force_reject=False):
    import torch.distributed as dist
    from hashlib import sha256

    # One ordered CPU collective on the existing DeepEP metadata group. A
    # different phase, step, layer ordinal, or native NVL geometry
    # cannot arm any participant. The provider derives slot stride
    # from its full NVL span, even above the 26,214 admission cap.
    key = int.from_bytes(sha256(f'{batch_id}/{ordinal}/{phase}/{nvl_bytes}'.encode()).digest()[:7], 'big')
    vote = torch.tensor((int(allowed and not force_reject), key, -key, int(not force_reject)),
                        dtype=torch.int64, device='cpu')
    dist.all_reduce(vote, op=dist.ReduceOp.MIN, group=group)
    accepted, lo, neg_hi, unforced = vote.tolist()
    return bool(accepted and lo == -neg_hi), not bool(unforced)


def _tra82_fused(owner, config, handle, operands, out, do_async):
    down, inverse, ids, weights = operands
    result, _, event = owner.buffer.combine_gather(
        x=down, handle=handle, gather_index=inverse, gather_topk_ids=ids,
        gather_weights=weights, out=out, out_topk_weights=None,
        topk_weights=None, bias=None, config=config, previous_event=None,
        async_finish=do_async, allocate_on_comm_stream=False,
    )
    return result, event


def _tra82_wait(event, stream, device, do_async):
    if torch.cuda.current_stream(device) != stream:
        raise RuntimeError('TRA-82 receiver changed the GEMM2 producer stream')
    if event.event is not None:
        event.current_stream_wait()
    elif do_async:
        raise RuntimeError('TRA-82 async combine lost its completion event')


def _tra82_shadow_record(record):
    import json
    from pathlib import Path

    path = Path('/public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/prefill-e2e-20261205/workspace/issue/history/development/TRA-82/TRA-82-rsi-AA/receipts') / f"shadow-rank{record['rank']}.jsonl"
    try:
        with path.open('a') as stream:
            stream.write(json.dumps(record, sort_keys=True) + '\n')
    except OSError:
        import logging
        logging.getLogger(__name__).exception('TRA-82 shadow receipt write failed')


def _tra82_shadow_phase(step, lengths, computed, phases={}):
    from pathlib import Path

    if 'phase' not in step:
        try:
            phase = (Path('/public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/prefill-e2e-20261205/workspace/issue/history/development/TRA-82/TRA-82-rsi-AA/receipts') / 'workload.phase').read_text().strip()
        except OSError:
            phase = 'idle'
        prompt = {'4k': 4096, '64k': 65536}.get(phase)
        if (not step['pure'] or prompt is None or not lengths or any(x != prompt for x in lengths)
                or (phase == '64k' and min(computed) < 58880)):
            phase = 'idle'
        step['phase'] = phase
    phase = step['phase']
    return phase, phases.setdefault(phase, {'compared': set(), 'forced': False})


def _tra82_select(invocation, output, down, inverse, ids, weights, stock_gather):
    import os
    from pathlib import Path
    from vllm.distributed import get_ep_group

    owner, handle, configs, step, ordinal, rows, sender = invocation
    group = get_ep_group().cpu_group
    batch_id, _, lengths, computed = _tra82_batch(step)
    phase, phase_state = _tra82_shadow_phase(step, lengths, computed)
    completed = phase_state['compared']
    open_shot = (phase != 'idle' and not step.get('shadow_attempted')
                 and batch_id not in completed and len(completed) < 2)
    scratch, reason, limit = None, 'outside_shadow_shot', 0
    if open_shot:
        scratch, reason, limit = _tra82_scratch(owner, handle, configs, rows, sender,
            output, down, inverse, ids, weights, stock_gather, True, group)
    # Optional rank-7 rejection applies to the first eligible batch only. Use
    # the recorded rejected batch to exercise the actual pre-entry gate.
    probe = (open_shot and scratch is not None and not phase_state['forced']
             and (Path('/public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/prefill-e2e-20261205/workspace/issue/history/development/TRA-82/TRA-82-rsi-AA/receipts') / 'reject-rank7-once').is_file())
    forced = probe and group.rank() == 7
    nvl_bytes = scratch[2] if scratch is not None else None
    agreed, any_forced = _tra82_vote(group, scratch is not None, batch_id, ordinal, phase, nvl_bytes, forced)
    if not open_shot:
        return False
    record = dict(phase=phase, batch=batch_id, ordinal=ordinal, rank=group.rank(), pid=os.getpid(),
                  rows=sender, sender_rows=sender, receive_rows=rows, slot_limit=limit, nvl_bytes=nvl_bytes)
    if not agreed:
        reasons = getattr(_tra82_select, 'rejections', None)
        if reasons is None:
            reasons = _tra82_select.rejections = set()
        # Bound ABI rejection records independently of numeric shots.
        if any_forced or (phase, reason, forced) not in reasons:
            reasons.add((phase, reason, forced))
            _tra82_shadow_record(dict(record, status='stock_vote', bf16_equal=None, changed=None,
                local_reason='forced_rank7' if forced else reason, forced_vote=any_forced,
                route_dtype=str(ids.dtype),
                route_stride=list(ids.stride()), weight_stride=list(weights.stride()),
                inverse_stride=list(inverse.stride()), down_stride=list(down.stride())))
        if any_forced:
            step['shadow_attempted'] = True
            phase_state['forced'] = True
        return False
    completed.add(batch_id)
    step['shadow_attempted'] = True
    handle[2]._tra82_armed = True
    output._tra82_aa = (handle, configs[1], (down, inverse, ids, weights), scratch[:2], record,
                        torch.cuda.current_stream(down.device))
    return False


def _tra82_compare(stock, fused, record):
    from hashlib import sha256

    stock_hash, fused_hash = sha256(), sha256()
    first_difference = None
    for start in range(0, stock.shape[0], 128):
        a = stock[start:start + 128].view(torch.int16).cpu().numpy().view('uint16')
        b = fused[start:start + 128].view(torch.int16).cpu().numpy().view('uint16')
        stock_hash.update(a)
        fused_hash.update(b)
        if first_difference is None:
            locations = (a != b).nonzero()
            if locations[0].size:
                row, col = int(locations[0][0]), int(locations[1][0])
                first_difference = [start + row, col, f'{a[row, col]:04x}', f'{b[row, col]:04x}']
    _tra82_shadow_record(dict(record, status='compared', bf16_equal=first_difference is None,
        changed=first_difference is not None,
        stock_sha256=stock_hash.hexdigest(), fused_sha256=fused_hash.hexdigest(),
        first_difference=first_difference))


def _tra82_finalize_selected(owner, payload, output, gathered, do_async):
    handle, config, operands, (fused_out, cloned_head), record, stream = payload
    device = operands[0].device
    if torch.cuda.current_stream(device) != stream:
        raise RuntimeError('TRA-82 finalizer changed the GEMM2 producer stream')
    stock, _, stock_event = owner.buffer.combine(
        x=gathered, handle=handle, topk_weights=None, config=config,
        previous_event=None, async_finish=do_async, allocate_on_comm_stream=False,
    )

    def _receiver():
        _tra82_wait(stock_event, stream, device, do_async)
        # The pinned cached notify changes only negative head values to other
        # negative values. Clone that mask into dead AB workspace after the
        # stock event, then give fused its own writable head. The five other
        # members are read-only in both combine launches.
        cloned_head.copy_(handle[5])
        fused_handle = (*handle[:5], cloned_head)
        fused, fused_event = _tra82_fused(owner, config, fused_handle, operands, fused_out, do_async)
        _tra82_wait(fused_event, stream, device, do_async)
        _tra82_compare(stock, fused, record)
        output.copy_(stock, non_blocking=True)

    if do_async:
        return _receiver
    _receiver()
    return None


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
        received, local_ids, weights, _, handle, event = self.buffer.dispatch(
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
        )
        if handle is None:
            raise RuntimeError("Fixed-capacity DeepEP HT requires a combine handle")
        if configs is not None:
            # Pin the combine config to this dispatch's receive prefix.
            # Replay gets a fresh prefix and cannot inherit this selection.
            handle[2]._hcu_pcp8_prefill_combine = (configs[1], configs[2])
        self.handles[dbo_current_ubatch_id()] = handle
        step = _tra82_state().get() if sender_int8 else None
        invocation = None
        if step is not None:
            ordinal = step['ordinal']
            step['ordinal'] += 1
            invocation = (self, handle, configs, step, ordinal, capacity, source_shape[0])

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
            # The fixed path may return no host counts. DeepEP fills the
            # unused route slots with -1. Count only live local routes.
            local_experts = num_experts // self.num_dispatchers()
            counts = count_expert_num_tokens(local_ids, local_experts, None)
            if sender_int8:
                meta = FixedHTInt8ExpertTokens(counts, None)
                if invocation is not None:
                    meta._tra82_invocation = invocation
                return x, scale, meta, local_ids, weights
            # DeepEP does not initialize the payload in unused receive
            # rows. Give the per-token quantizer defined input there.
            x.masked_fill_((local_ids == -1).all(dim=1, keepdim=True), 0)
            return x, None, FixedHTExpertTokens(counts, None), local_ids, weights

        return receive


    def _finalize(self, output, fused_expert_output, topk_weights, topk_ids,
                  apply_router_weight_on_input, weight_and_reduce_impl, do_async):
        from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import TopKWeightAndReduceNoOP

        handle = self.handles[dbo_current_ubatch_id()]
        armed = handle is not None and len(handle) == 6 and getattr(handle[2], '_tra82_armed', False)
        payload = getattr(fused_expert_output, '_tra82_aa', None)
        if not armed:
            if payload is not None:
                raise RuntimeError('TRA-82 payload arrived without an admitted handle')
            return super()._finalize(output, fused_expert_output, topk_weights, topk_ids,
                apply_router_weight_on_input, weight_and_reduce_impl, do_async)
        del handle[2]._tra82_armed
        if (payload is None or dbo_enabled() or handle is not payload[0]
                or type(weight_and_reduce_impl) is not TopKWeightAndReduceNoOP):
            raise RuntimeError('TRA-82 admitted invocation lost its payload, handle or finalizer ABI')
        del fused_expert_output._tra82_aa
        return _tra82_finalize_selected(self, payload, output, fused_expert_output, do_async)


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
