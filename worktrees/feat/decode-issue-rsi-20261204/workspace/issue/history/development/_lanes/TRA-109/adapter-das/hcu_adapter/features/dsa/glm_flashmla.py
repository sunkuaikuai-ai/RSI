# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Route GLM DSA deployments through Core's CLI-aware model."""

from copy import copy
import os

SUPPORTED_ARCHES = frozenset({"gfx936", "gfx938"})
ARCH = "HcuGlmMoeDsaFlashMLAForCausalLM"
OP_NAME = "hcu_glm52_gfx936_dsa_indexer"
_MODEL = "vllm.model_executor.models.deepseek_v2:GlmMoeDsaForCausalLM"
_registered = False


def register_model():
    from vllm import ModelRegistry

    global _registered
    if _registered:
        return
    if ARCH in ModelRegistry.get_supported_archs():
        raise RuntimeError("GLM FlashMLA model registration has another owner")
    ModelRegistry.register_model(ARCH, _MODEL)
    _registered = True


def _require_provider():
    from hcu_adapter.bridges.vllm_sparse_flashmla import require_available

    require_available()


def configure(config, architecture):
    model = getattr(config, "model_config", None)
    hf = getattr(model, "hf_text_config", None)
    backend = getattr(getattr(config, "attention_config", None), "backend", None)
    if (
        architecture not in SUPPORTED_ARCHES
        or getattr(hf, "model_type", None) != "glm_moe_dsa"
        or getattr(model, "quantization", None) != "slimquant_w4a8"
        or getattr(backend, "name", backend) != "FLASHMLA_SPARSE"
    ):
        return
    if (
        config.cache_config.cache_dtype != "fp8_ds_mla"
        or (hf.index_n_heads, hf.index_topk, hf.index_head_dim) != (32, 2048, 128)
    ):
        raise ValueError("GLM FLASHMLA_SPARSE requires fp8_ds_mla and FP8 DSA with 32x128 queries and top-k 2048")
    parallel = config.parallel_config
    if (
        config.speculative_config is not None
        or config.attention_config.hisparse_config is not None
        or parallel.prefill_context_parallel_size != 1
        or parallel.decode_context_parallel_size != 1
        or parallel.data_parallel_size != 1
        or parallel.enable_expert_parallel
    ):
        raise ValueError("GLM FLASHMLA_SPARSE requires plain TP with no speculative decoding or HiSparse")

    _require_provider()
    original = model.hf_config
    selected = copy(original)
    selected.architectures = [ARCH]
    model.hf_config = selected
    if model.hf_text_config is original:
        model.hf_text_config = selected

    load = config.load_config
    if load.load_format in ("auto", "safetensors") and load.safetensors_load_strategy is None:
        # Read each shard sequentially instead of faulting pages separately
        # from every TP worker on storage with expensive random reads.
        load.safetensors_load_strategy = "eager"

    compiler = config.compilation_config.inductor_compile_config
    compiler["combo_kernels"] = False
    compiler["benchmark_combo_kernel"] = False
    # Torch 2.13's serialized artifacts can reuse a rank-local BMM buffer
    # on a different GPU or fail serialization. This also defaults AOT off.
    os.environ.setdefault("VLLM_DISABLE_COMPILE_CACHE", "1")


def add_indexer_split(compilation):
    splitting_ops = compilation.splitting_ops
    op = "vllm::" + OP_NAME
    if (
        splitting_ops is not None
        and not compilation.use_inductor_graph_partition
        and op not in splitting_ops
    ):
        compilation.splitting_ops = [*splitting_ops, op]
