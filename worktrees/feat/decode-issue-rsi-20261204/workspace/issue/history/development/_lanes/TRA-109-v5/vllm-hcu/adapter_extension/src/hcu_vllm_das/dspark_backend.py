# SPDX-License-Identifier: Apache-2.0
"""Default to the admitted W4A8 draft LL path, with an explicit AG/RS opt-out."""

KEY = "hcu_dsv41_dspark_draft_backend"


def native_draft_ll_requested(config):
    extra = getattr(config, "additional_config", None)
    if extra is None:
        extra = {}
    if not isinstance(extra, dict):
        raise ValueError("DSpark additional_config must be a dict")
    explicit = KEY in extra
    backend = extra.get(KEY, "deepep_low_latency")
    if backend == "allgather_reducescatter":
        return False
    if backend != "deepep_low_latency":
        raise ValueError("Unsupported HCU DSpark draft backend: " + str(backend))
    if not explicit:
        # Other models and deployment geometries retain the native AG/RS
        # policy. Explicit requests keep the strict diagnostic error path.
        try:
            return _validate(config)
        except (AttributeError, ImportError, OSError, ValueError):
            return False
    return _validate(config)


def _validate(config):
    from .dspark_agrs import _owned_quant_kind, draft_config, is_owned_draft
    from .dspark_graph import native_decode_dspark, token_capacity, validate_graph_capacity
    from .dsv41_decode_dbo import dbo_bridge_enabled

    if (_owned_quant_kind(config) != "ct_w4a8"
            or not native_decode_dspark(config) or is_owned_draft(config)):
        raise ValueError("W4A8 draft LL requires the native CT TP1 DP/EP target")
    # Reuse all default feature, topology and graph capacity checks without
    # constructing any model, communicator or transport resource. Under
    # HCU_DSV41_DECODE_DBO=1, AG-RS still forbids DBO while shared LL draft
    # admits it (target runs 2-ubatch DBO; draft stays single-ubatch).
    p = config.parallel_config
    if p.enable_dbo and dbo_bridge_enabled():
        spec = config.speculative_config
        if (spec is None or spec.method != "dspark"
                or spec.draft_model_config.hf_config.model_type
                not in ("deepseek_v41", "deepseek_v41_text")):
            raise ValueError("W4A8 draft LL requires native V41 DSpark")
        if (config.lora_config is not None or p.enable_eplb or p.enable_elastic_ep
                or config.kernel_config.monokernel or not config.use_v2_model_runner
                or config.kernel_config.moe_backend != "deep_gemm"):
            raise ValueError("W4A8 draft LL under DBO requires V2 DeepGEMM without LoRA/EPLB/ElasticEP/monokernel")
        if not config.model_config.enforce_eager or not spec.draft_model_config.enforce_eager:
            validate_graph_capacity(config)
        token_capacity(config)
    else:
        draft_config(config)
    from deep_ep import Buffer
    from .dspark_ll import validate_legacy_ipc

    from .dspark_ll_quant import receiver_quantizer_available

    parallel = getattr(config.speculative_config, 'target_parallel_config', None)
    if parallel is None:
        parallel = config.parallel_config
    validate_legacy_ipc(Buffer, parallel.data_parallel_size)
    if not receiver_quantizer_available():
        raise ValueError("W4A8 draft LL requires vLLM public per-token INT8 quantization")
    return True
