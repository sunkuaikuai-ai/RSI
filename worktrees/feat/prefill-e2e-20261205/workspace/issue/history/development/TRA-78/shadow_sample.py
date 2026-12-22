"""Temporary worker code used by the live TRA-78 shadow pass."""


def _tra78_shadow_begin(owner, x):
    import json
    import os
    from pathlib import Path

    try:
        phase = Path(_tra78_phase_file()).read_text().strip()
    except OSError:
        return None
    if phase not in ('4k', '64k') or not x.is_cuda:
        return None
    seen = getattr(_tra78_shadow_begin, 'seen', None)
    if seen is None:
        seen = _tra78_shadow_begin.seen = set()
    shape = tuple(x.shape)
    key = (phase, shape)
    if key not in seen and len(seen) < 96:
        print('RPS_TRA78_SHAPE ' + json.dumps(dict(phase=phase, pid=os.getpid(),
                                                  shape=shape)), flush=True)
    if key in seen or shape != (32768, 15360):
        if len(seen) < 96:
            seen.add(key)
        return None
    seen.add(key)
    report = dict(phase=phase, pid=os.getpid(), shape=shape, sample_rows=256)
    sample = None
    try:
        proj = owner.model.main_proj
        weight = proj.weight
        stats = torch.cuda.memory_stats(x.device)
        report.update(
            free_before=torch.cuda.mem_get_info(x.device)[0],
            allocated_before=torch.cuda.memory_allocated(x.device),
            reserved_before=torch.cuda.memory_reserved(x.device),
            large_pool_idle=max(0, stats['reserved_bytes.large_pool.current']
                                - stats['active_bytes.large_pool.current']),
            architecture=torch.cuda.get_device_properties(x.device).gcnArchName,
            weight_type=type(weight).__name__,
            weight_dtype=str(weight.dtype),
            weight_stride=weight.stride(),
            weight_inference=weight.is_inference(),
            provider=getattr(getattr(proj.quant_method, '_gemm_impl', None), '__name__', None),
        )
        candidate = _dspark_main_proj_try(owner, x)
        if candidate is None:
            report['status'] = 'candidate fallback'
        else:
            packed = _dspark_main_proj_slot[4]
            report['packed_stride'] = packed.stride()
            report['weight_bitwise'] = bool(torch.equal(weight.view(torch.int16),
                                                        packed.view(torch.int16)))
            sample = candidate[::128].contiguous()
            del candidate
            report['status'] = 'sampled'
    except Exception as error:
        report.update(status='shadow error', error=type(error).__name__ + ': ' + str(error))
    finally:
        _tra78_shadow_release()
    return sample, report


def _tra78_shadow_release():
    global _dspark_main_proj_slot
    _dspark_main_proj_slot = NotImplemented


def _tra78_shadow_end(shadow, stock):
    import json

    if shadow is None:
        return
    sample, report = shadow
    if sample is not None:
        try:
            expected = stock[::128]
            a, b = expected.float(), sample.float()
            finite = bool((a.isfinite().all() & b.isfinite().all()).item())
            if finite:
                delta = a - b
                scale = a.square().sum().item()
                error = delta.square().sum().item()
                a_bits, b_bits = (x.view(torch.int16).int() for x in (expected, sample))
                ulp = (torch.where(a_bits < 0, -32768 - a_bits, a_bits)
                       - torch.where(b_bits < 0, -32768 - b_bits, b_bits)).abs()
                report.update(max_abs=delta.abs().max().item(),
                              max_ulp=int(ulp.max().item()),
                              relative_l2=(error / scale) ** 0.5 if scale else None,
                              changed=int(torch.count_nonzero(delta).item()))
            report['finite'] = finite
            report['compared'] = sample.numel()
            _tra78_shadow_compared()
        except Exception as error:
            report.update(status='comparison error', error=type(error).__name__ + ': ' + str(error))
    print('RPS_TRA78_SHADOW ' + json.dumps(report), flush=True)


def _tra78_shadow_compared():
    """RSI witness for a real output comparison."""
