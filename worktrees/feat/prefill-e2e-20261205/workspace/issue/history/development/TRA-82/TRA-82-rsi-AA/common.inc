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
