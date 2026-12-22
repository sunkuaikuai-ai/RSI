def _tra82_shadow_record(record):
    import json
    from pathlib import Path

    path = Path(__SHADOW_DIR__) / f"shadow-rank{record['rank']}.jsonl"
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
            phase = (Path(__SHADOW_DIR__) / 'workload.phase').read_text().strip()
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
             and (Path(__SHADOW_DIR__) / 'reject-rank7-once').is_file())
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
