def _tra81_shadow_begin(manager, batch):
    import os

    shots = getattr(_tra81_shadow_begin, 'shots', {})
    if shots.get('4k') == 2 and shots.get('64k') == 2:
        return None
    try:
        with open(__TRA81_PHASE_PATH__, encoding='utf-8') as phase_file:
            phase = phase_file.read().strip()
    except OSError:
        return None
    expected = {'4k': (0, 4096, 4096), '64k': (58880, 6656, 65536)}.get(phase)
    if expected is None:
        return None
    global_batch = manager.global_batch
    scheduled = global_batch.num_scheduled_tokens.tolist()
    host_starts = global_batch.num_computed_tokens_np.tolist()
    prompts = global_batch.prefill_len_np.tolist()
    if expected not in zip(host_starts, scheduled, prompts):
        return None
    shot = shots.get(phase, 0) + 1
    if shot > 2:
        return None
    shots[phase] = shot
    _tra81_shadow_begin.shots = shots
    receipt = {
        'rank': manager.pcp_rank, 'pid': os.getpid(), 'phase': phase, 'shot': shot,
        'scheduled_tokens': scheduled, 'host_start_positions': host_starts,
        'prompt_tokens': prompts,
        'padded_rows': batch.positions.numel(),
    }
    try:
        # Read the actual step's device positions, including the scheduler's cursor.
        indices = global_batch.query_start_loc[:-1].long()
        receipt['start_positions'] = global_batch.positions.index_select(0, indices).tolist()
        receipt['batch'] = [list(global_batch.req_ids), scheduled, receipt['start_positions']]
    except Exception as error:
        receipt['start_positions'] = []
        receipt['batch'] = [list(global_batch.req_ids), scheduled, []]
        receipt['start_error'] = f'{type(error).__name__}: {error}'
    return receipt


def _tra81_shadow_compare(layout, kind, stock, build):
    import hashlib
    import json
    from pathlib import Path

    receipt = layout.shadow_receipt
    ordinal = layout.shadow_ordinal
    layout.shadow_ordinal += 1
    row = dict(receipt, kind=kind, ordinal=ordinal, status='error', equal=False,
               stock_sha256={}, candidate_sha256={}, first_difference=None)
    try:
        candidate = build()
        assert stock.keys() == candidate.keys()
        for name, left in stock.items():
            right = candidate[name]
            left, right = left.detach().cpu().contiguous(), right.detach().cpu().contiguous()
            row['stock_sha256'][name] = hashlib.sha256(left.numpy().tobytes()).hexdigest()
            row['candidate_sha256'][name] = hashlib.sha256(right.numpy().tobytes()).hexdigest()
            if left.shape != right.shape or left.dtype != right.dtype:
                if row['first_difference'] is None:
                    row['first_difference'] = {'tensor': name, 'stock_shape': list(left.shape),
                                               'candidate_shape': list(right.shape),
                                               'stock_dtype': str(left.dtype),
                                               'candidate_dtype': str(right.dtype)}
            elif not torch.equal(left, right) and row['first_difference'] is None:
                left, right = left.flatten(), right.flatten()
                idx = int((left != right).nonzero()[0, 0])
                row['first_difference'] = {'tensor': name, 'index': idx,
                                           'stock': int(left[idx]), 'candidate': int(right[idx])}
        if kind == 'swa_positions':
            mask = layout.live_rows.detach().cpu()
            row['padding_rows'] = int((~mask).sum())
            row['padding_zero'] = bool((stock['positions'].detach().cpu()[~mask] == 0).all())
        else:
            row['ring_capacity'] = int(layout.shadow_ring_capacity)
            row['ring_key_count'] = stock['packed_keys'].numel()
            row['valid_ring_keys'] = int((stock['packed_keys'].detach().cpu() >= 0).sum())
            slots = stock['ring_write_slots'].detach().cpu()
            written = slots[slots >= 0]
            row['ring_write_count'] = written.numel()
            row['unique_ring_writes'] = written.numel() == written.unique().numel()
        row['equal'] = row['first_difference'] is None and 'start_error' not in row
        row['status'] = 'compared'
    except Exception as error:
        row['error'] = f'{type(error).__name__}: {error}'
    try:
        output = Path(__TRA81_PHASE_PATH__).with_name(f"shadow-rank{row['rank']}.jsonl")
        with output.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(row, sort_keys=True) + '\n')
    except OSError:
        # Missing receipts fail admission in the parent. Keep every stock result.
        pass
