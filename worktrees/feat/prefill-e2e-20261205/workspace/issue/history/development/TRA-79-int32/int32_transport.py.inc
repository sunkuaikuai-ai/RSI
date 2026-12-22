class _Int32PromptList:
    """Sender-only reducer. An unpatched receiver reconstructs a Python list."""

    def __init__(self, ids):
        self.ids = ids

    def __reduce__(self):
        return list, (self.ids,)


def _int32_prompt_wire_pair(packed):
    # Preserve the original list identity: distinct lists on the Worker when
    # the Scheduler supplied distinct lists. Pickle memoizes `packed` once.
    return _Int32PromptList(packed), _Int32PromptList(packed)


def _pack_long_prompt_for_rpc(config, output):
    if not output.scheduled_new_reqs:
        return output
    parallel = config.parallel_config
    if (
        not config.use_v2_model_runner
        or config.scheduler_config.async_scheduling
        or config.kv_transfer_config is not None
        or config.ec_transfer_config is not None
        or not config.model_config.enforce_eager
        or config.model_config.quantization != "hcu_dsv41_ct_w4a8"
        or config.speculative_config is None
        or config.speculative_config.method != "dspark"
        or parallel.prefill_context_parallel_size != 8
        or parallel.data_parallel_size != 1
        or parallel.pipeline_parallel_size != 1
        or parallel.tensor_parallel_size != 1
        or parallel.decode_context_parallel_size != 1
    ):
        return output

    rows = None
    for index, request in enumerate(output.scheduled_new_reqs):
        prompt, prefill = request.prompt_token_ids, request.prefill_token_ids
        if (
            type(prompt) is not list
            or type(prefill) is not list
            or len(prompt) < 4096
            or request.prompt_embeds is not None
            or request.prompt_is_token_ids is not None
            or request.mm_features
            or request.pooling_params is not None
            or prompt is prefill
            or prompt != prefill
        ):
            continue
        try:
            packed = array("i", prompt)
        except (OverflowError, TypeError):
            continue
        if packed.itemsize != 4:
            continue
        if rows is None:
            rows = output.scheduled_new_reqs.copy()
        wire_request = copy(request)
        wire_request.prompt_token_ids, wire_request.prefill_token_ids = (
            _int32_prompt_wire_pair(packed)
        )
        rows[index] = wire_request
    if rows is None:
        return output
    wire_output = copy(output)
    wire_output.scheduled_new_reqs = rows
    return wire_output
