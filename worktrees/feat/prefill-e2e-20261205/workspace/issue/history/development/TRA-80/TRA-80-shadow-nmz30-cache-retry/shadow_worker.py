"""Functions staged into the stock runner by shadow_tra80.py."""


def _tra80_write(record):
    import json
    from pathlib import Path

    path = Path(_tra80_directory()) / ('worker-%s.jsonl' % record['pid'])
    with path.open('a') as output:
        output.write(json.dumps(record, separators=(',', ':')) + '\n')


def _tra80_error(record, error):
    record.update(status='error', error=f'{type(error).__name__}: {error}')
    try:
        _tra80_write(record)
    except OSError as log_error:
        print(f'TRA-80 shadow record failed: {log_error}', flush=True)


def _tra80_hash(tensor):
    import hashlib

    return hashlib.sha256(tensor.contiguous().view(torch.uint8).numpy()).hexdigest()


def _tra80_weight_abi(model):
    import hashlib

    proj, norm = model.main_proj, model.main_norm
    weights = {'projection': proj.weight, 'norm': norm.weight}
    if proj.bias is not None:
        weights['bias'] = proj.bias
    key = tuple((name, t.data_ptr(), tuple(t.shape), tuple(t.stride()), str(t.dtype))
                for name, t in weights.items())
    cached = getattr(_tra80_weight_abi, 'cached', None)
    if cached is not None and cached[0] == key:
        return cached[1]
    abi = {'projection_type': type(proj).__qualname__,
           'quant_method': type(proj.quant_method).__qualname__,
           'gemm': getattr(getattr(proj.quant_method, '_gemm_impl', None), '__qualname__', None),
           'norm_type': type(norm).__qualname__,
           'norm_epsilon': getattr(norm, 'variance_epsilon', None), 'tensors': {}}
    for name, weight in weights.items():
        if not weight.is_contiguous():
            raise ValueError(f'{name} weight is not contiguous')
        digest = hashlib.sha256()
        flat = weight.view(-1)
        for start in range(0, flat.numel(), 2 * 1024**2):
            chunk = flat[start:start + 2 * 1024**2].cpu()
            digest.update(chunk.view(torch.uint8).numpy())
        abi['tensors'][name] = dict(shape=list(weight.shape), stride=list(weight.stride()),
                                    dtype=str(weight.dtype), sha256=digest.hexdigest())
    _tra80_weight_abi.cached = key, abi
    return abi


def _tra80_rows(restore, logits, padded):
    owners = restore // padded
    rows = set(logits.tolist())
    for rank in range(8):
        owned = (owners == rank).nonzero().flatten().tolist()
        if owned:
            rows.update(owned[i * (len(owned) - 1) // 4] for i in range(5))
    return torch.tensor(sorted(rows), dtype=torch.int64)


def _tra80_host_rows(tensor, rows):
    # Select with views so this also works without driver allocation headroom.
    if tensor.stride(-1) != 1:
        raise ValueError('shadow row copies require a contiguous feature dimension')
    result = torch.empty((len(rows), tensor.shape[1]), dtype=tensor.dtype, device='cpu')
    for index, row in enumerate(rows.tolist()):
        result[index].copy_(tensor[row])
    return result


def _tra80_headroom(device, phase, estimate, record):
    from time import perf_counter

    required = max(512 * 1024**2, estimate + 256 * 1024**2)
    free, total = torch.cuda.mem_get_info(device)
    allocated = torch.cuda.memory_allocated(device)
    reserved = torch.cuda.memory_reserved(device)
    memory = record['memory'] = dict(free_before=free, total=total, required_free=required,
                                    allocation_estimate=estimate, allocated_before=allocated,
                                    reserved_before=reserved, free_at_gate=free)
    released = getattr(_tra80_headroom, 'attempted_phases', None)
    if released is None:
        released = _tra80_headroom.attempted_phases = set()
    if free >= required:
        memory['cache_release'] = 'not-needed'
    elif phase in released:
        memory['cache_release'] = 'already-attempted'
    elif reserved - allocated < required - free:
        memory['cache_release'] = 'cached-gap-too-small'
    elif torch.cuda.get_allocator_backend() != 'native' or torch.cuda.is_current_stream_capturing():
        memory['cache_release'] = 'unsupported-allocator-or-capture'
    else:
        released.add(phase)
        memory['cache_release'] = 'attempted'
        started = perf_counter()
        try:
            torch.cuda.empty_cache()
        finally:
            memory['cache_release_ms'] = (perf_counter() - started) * 1000
        free, _ = torch.cuda.mem_get_info(device)
        memory.update(cache_release='completed', free_at_gate=free, free_after_release=free,
                      allocated_after_release=torch.cuda.memory_allocated(device),
                      reserved_after_release=torch.cuda.memory_reserved(device))
    return free >= required


def _tra80_start(self, num_spec_tokens, hidden, auxiliary):
    import hashlib
    import json
    import os
    from pathlib import Path

    try:
        phase = (Path(_tra80_directory()) / 'workload.phase').read_text().strip()
    except OSError:
        return None
    if phase not in ('4k', '64k'):
        return None
    manager = self.pcp_manager
    record = dict(phase=phase, pid=os.getpid(), rank=manager.pcp_rank)
    try:
        batch = manager.global_batch
        projector = _tra80_projector(self, num_spec_tokens, auxiliary, batch)
        if projector is None:
            return None
        n = batch.num_reqs
        lengths = batch.prefill_len_np[:n].tolist()
        computed = batch.num_computed_prefill_tokens_np[:n].tolist()
        prompt = 4096 if phase == '4k' else 65536
        if lengths != [prompt] * n or (phase == '64k' and min(computed) < 58880):
            return None
        scheduled = batch.num_scheduled_tokens[:n].tolist()
        record['batch'] = hashlib.sha256(json.dumps(
            [phase, batch.req_ids, lengths, computed, scheduled]).encode()).hexdigest()
        rows, width = hidden.shape
        record['geometry'] = dict(local_padded=rows, global_rows=batch.num_tokens,
                                  width=width, requests=n, scheduled=scheduled,
                                  computed=computed, prompt_lengths=lengths)
        attempts = getattr(_tra80_start, 'attempts', None)
        if attempts is None:
            attempts = _tra80_start.attempts = {}
        previous = attempts.setdefault(phase, set())
        if rows in previous or len(previous) >= 4:
            return None
        previous.add(rows)
        if (not hidden.is_cuda or hidden.dtype != torch.bfloat16 or width != 5120
                or manager.pcp_world_size != 8 or not 0 < rows <= 4096
                or not 0 < batch.num_tokens <= 8 * rows
                or not 0 < batch.logits_indices.numel() <= 16
                or len(auxiliary) != 3 or any(t.shape != hidden.shape
                    or t.dtype != hidden.dtype or t.device != hidden.device for t in auxiliary)):
            raise ValueError('unexpected PCP activation geometry')
        restore = manager._hidden_restore_idx.cpu()
        logits = batch.logits_indices.cpu().long()
        if (restore.numel() != batch.num_tokens or restore.min() < 0
                or restore.max() >= 8 * rows or logits.min() < 0
                or logits.max() >= batch.num_tokens):
            raise ValueError('invalid canonical PCP restore indices')
        context_rows = _tra80_rows(restore, logits, rows)
        context_source, logits_source = restore[context_rows], restore[logits]
        context_owned = context_source // rows == manager.pcp_rank
        logits_owned = logits_source // rows == manager.pcp_rank
        context_candidate = None
        # Allow for concatenation, linear/norm outputs, a second input-sized
        # temporary and driver/library workspace.
        estimate = 8 * rows * width * hidden.element_size()
        if not _tra80_headroom(hidden.device, phase, estimate, record):
            record['projection_skip'] = 'insufficient driver headroom'
            logits_candidate = _tra80_host_rows(hidden, logits_source[logits_owned] % rows)
        else:
            packet = manager._tra80_local_sample_packet(hidden, batch.logits_indices)
            logits_candidate = packet.cpu()[logits_owned]
            del packet
            with use_workspace_lane(self._draft_workspace_lane):
                projected = projector(auxiliary)
                if projected.shape != hidden.shape or projected.dtype != torch.bfloat16:
                    raise ValueError('unexpected DSpark projection output')
                context_candidate = _tra80_host_rows(projected, context_source[context_owned] % rows)
                del projected
        record['logits_rows'] = logits.tolist()
        record['logits_source'] = logits_source.tolist()
        record['context_rows'] = context_rows.tolist()
        record['context_source'] = context_source.tolist()
        record['restore_sha256'] = _tra80_hash(restore)
        record['memory']['free_after_probe'] = torch.cuda.mem_get_info(hidden.device)[0]
        record['memory']['reserved_after_probe'] = torch.cuda.memory_reserved(hidden.device)
        return record, logits, logits_owned, logits_candidate, context_rows, context_owned, context_candidate
    except Exception as error:
        _tra80_error(record, error)
        return None


def _tra80_compare(stock, owned, candidate):
    expected = stock[owned].contiguous()
    if expected.dtype != torch.bfloat16 or candidate.dtype != expected.dtype or expected.shape != candidate.shape:
        raise ValueError('unexpected BF16 comparison geometry')
    diff = expected.view(torch.int16) != candidate.view(torch.int16)
    return dict(stock_sha256=_tra80_hash(stock), owner_stock_sha256=_tra80_hash(expected),
                owner_candidate_sha256=_tra80_hash(candidate), rows=expected.shape[0],
                elements=expected.numel(), changed=int(diff.sum().item()),
                changed_owner_row_offsets=diff.any(dim=1).nonzero().flatten().tolist(),
                finite=bool(expected.isfinite().all() and candidate.isfinite().all()))


def _tra80_stock_logits(shadow, hidden):
    record, logits, owned, candidate, *_ = shadow
    try:
        stock = _tra80_host_rows(hidden, logits)
        record['logits'] = _tra80_compare(stock, owned, candidate)
    except Exception as error:
        _tra80_error(record, error)
        return None
    return shadow


def _tra80_finish(shadow, draft):
    record, _, _, _, rows, owned, candidate = shadow
    try:
        if candidate is not None:
            stock = _tra80_host_rows(draft.hidden_states, rows)
            record['context'] = _tra80_compare(stock, owned, candidate)
        global_rows = record['geometry']['global_rows']
        positions = draft.context_positions[:global_rows].cpu()
        groups = draft._context_slot_mappings
        used = ([0] if draft._layer_group_idx is None else
                sorted({g for g in draft._layer_group_idx if g is not None}))
        record['stock_context'] = dict(positions=positions[rows].tolist(),
                                       positions_sha256=_tra80_hash(positions), slots={})
        for group in used:
            slots = groups[group][:global_rows].cpu()
            record['stock_context']['slots'][str(group)] = dict(
                rows=slots[rows].tolist(), active_rows=int((slots >= 0).sum().item()),
                sha256=_tra80_hash(slots))
        record['weight_abi'] = _tra80_weight_abi(draft.model.model)
        record['status'] = 'compared' if candidate is not None else 'logits-only'
        _tra80_shadow_compared(record)
    except Exception as error:
        _tra80_error(record, error)


def _tra80_shadow_compared(record):
    _tra80_write(record)
