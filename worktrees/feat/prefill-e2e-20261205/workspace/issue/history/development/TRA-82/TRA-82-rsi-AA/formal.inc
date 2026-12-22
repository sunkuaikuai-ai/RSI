def _tra82_select(invocation, output, down, inverse, ids, weights, stock_gather):
    from vllm.distributed import get_ep_group

    owner, handle, configs, step, ordinal, rows, sender = invocation
    group = get_ep_group().cpu_group
    batch_id, _, _, _ = _tra82_batch(step)
    scratch = None
    if step['pure']:
        scratch, _, _ = _tra82_scratch(owner, handle, configs, rows, sender, output,
                                      down, inverse, ids, weights, stock_gather, False, group)
    nvl_bytes = scratch[2] if scratch is not None else None
    agreed, _ = _tra82_vote(group, scratch is not None, batch_id, ordinal, 'formal', nvl_bytes)
    if not agreed:
        return False
    handle[2]._tra82_armed = True
    output._tra82_aa = (handle, configs[1], (down, inverse, ids, weights), scratch[0],
                        torch.cuda.current_stream(down.device))
    return True


def _tra82_finalize_selected(owner, payload, output, gathered, do_async):
    handle, config, operands, out, stream = payload
    device = operands[0].device
    if torch.cuda.current_stream(device) != stream:
        raise RuntimeError('TRA-82 finalizer changed the GEMM2 producer stream')
    result, event = _tra82_fused(owner, config, handle, operands, out, do_async)

    def _receiver():
        # Keep every GEMM2/route operand and the native handle through the wait.
        _tra82_wait(event, stream, operands[0].device, do_async)
        output.copy_(result, non_blocking=True)

    if do_async:
        return _receiver
    _receiver()
    return None
