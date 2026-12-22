def compressor_kv_score() -> torch.Tensor:
    x = hidden_states
    w = compressor.fused_wkv_wgate.weight

    def stock_mm():
        return torch.mm(x, w.T, out_dtype=torch.float32)

    if (x.shape != (4096, 5120) or w.shape != (1024, 5120)
            or x.dtype != torch.bfloat16 or w.dtype != torch.bfloat16
            or not x.is_cuda or x.device != w.device
            or not x.is_contiguous() or not w.is_contiguous()
            or compressor.compress_ratio != 2 or compressor.pcp_size != 8
            or compressor.pcp_rank != 0 or '.layers.2.' not in compressor.prefix):
        return stock_mm()

    import json
    import os
    from pathlib import Path

    phase_path = Path(__PHASE_FILE__)
    try:
        if phase_path.read_text().strip() != '64k':
            return stock_mm()
        # The exclusive create consumes the shot even if admission or comparison fails.
        with phase_path.with_name('shadow-rank0.claim').open('x'):
            pass
    except OSError:
        return stock_mm()

    receipt = dict(rank=0, pid=os.getpid(), phase='64k', shot=1,
                   prefix=compressor.prefix, shape=[4096, 5120, 1024],
                   status='error', extra_tensor_bytes=32 * 1024**2)

    def save_receipt():
        try:
            path = phase_path.with_name('shadow-rank0.jsonl')
            with path.open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(receipt, allow_nan=False) + '\n')
        except (OSError, ValueError):
            pass

    try:
        import numpy as np

        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError('probe requires eager execution')
        free_bytes, _ = torch.cuda.mem_get_info(x.device)
        receipt['free_bytes_before'] = free_bytes
        if free_bytes < 64 * 1024**2:
            raise RuntimeError('under 64 MiB of free device memory for this shot')
        stream = torch.cuda.current_stream(x.device)
        start, stock_done, split_done = (torch.cuda.Event(enable_timing=True) for _ in range(3))
        start.record(stream)
    except (RuntimeError, OSError, ImportError) as error:
        receipt['error'] = str(error)
        save_receipt()
        return stock_mm()

    stock = stock_mm()
    try:
        stock_done.record(stream)
        split = torch.cat((
            torch.mm(x, w[:512].T, out_dtype=torch.float32),
            torch.mm(x, w[512:].T, out_dtype=torch.float32),
        ), dim=1)
        split_done.record(stream)
        split_done.synchronize()
        receipt['stock_ms'] = start.elapsed_time(stock_done)
        receipt['split_ms'] = stock_done.elapsed_time(split_done)
        if stock.shape != split.shape or stock.dtype != torch.float32 or split.dtype != torch.float32:
            raise RuntimeError('projection output shape or FP32 dtype mismatch')
        left = stock.detach().cpu().numpy()
        right = split.detach().cpu().numpy()
        del split
        max_abs = sum_abs = sum_sq = 0.0
        unequal = 0
        for offset in range(0, 4096, 128):
            a = left[offset:offset + 128]
            b = right[offset:offset + 128]
            if not np.isfinite(a).all() or not np.isfinite(b).all():
                raise RuntimeError('nonfinite FP32 projection element')
            diff = np.abs(a.astype(np.float64) - b)
            max_abs = max(max_abs, float(diff.max()))
            sum_abs += float(diff.sum())
            sum_sq += float((diff * diff).sum())
            unequal += int(np.count_nonzero(diff))
        receipt.update(status='compared', elements=int(left.size), unequal=unequal,
                       max_abs=max_abs, mean_abs=sum_abs / left.size,
                       rms_error=(sum_sq / left.size)**0.5)
    except Exception as error:
        receipt['error'] = f'{type(error).__name__}: {error}'
    save_receipt()
    return stock
