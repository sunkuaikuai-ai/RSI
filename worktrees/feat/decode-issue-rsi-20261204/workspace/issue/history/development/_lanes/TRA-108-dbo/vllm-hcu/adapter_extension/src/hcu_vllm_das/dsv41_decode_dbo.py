# SPDX-License-Identifier: Apache-2.0
"""V2 microbatching (DBO) enablement bridge for DSV4.1 CT W4A8 Decode FULL Graph.

Opt-in via HCU_DSV41_DECODE_DBO=1 together with vLLM's --enable-dbo.
When unset or 0, Core VllmConfig, UBatchRunner, and Engram stay untouched and
HCU_DSV41_LL_SHARED_OVERLAP=aux continues to run unchanged.

Concrete Core blockers bridged for the admitted TP1/DP>1/EP/PCP1/DCP1/PP1
DeepSeek-V4.1 CT W4A8 Decode + DSpark topology:
1. VllmConfig._resolve_and_verify_engram_config rejects DeepseekV41ForCausalLM
   with engram_layer_ids + use_ubatching.
2. VllmConfig._get_dbo_unsupported_features rejects DSpark spec decode,
   multimodal-declared text-only decode, and SWA+MLA hybrid attention.
3. vllm.v1.worker.gpu.ubatch_utils.merge_ubatch_outputs assumes flat tensor
   tuples and crashes on (hidden_states, list[aux_hidden_states]) for DSpark.
4. vllm.v1.worker.gpu.ubatch_utils.create_ubatch_slices splits odd-request
   uniform decode batches mid-request, and slice_model_inputs does not slice
   Engram's per-request lookback_token_ids.
5. Engram.staged_rows and Engram._prefetch_done are single-slot buffers that
   ubatch 1 would overwrite before ubatch 0 reaches Engram layers 1 and 14.
"""
from __future__ import annotations

import functools
import inspect
import logging
import os
from threading import RLock

import torch

_ENV_FLAG = "HCU_DSV41_DECODE_DBO"
_LOCK = RLock()
_INSTALLED = False
_MARKER = "_hcu_dsv41_decode_dbo_wrapped"
_logger = logging.getLogger("vllm." + __name__)

_ADMITTED_DBO_REASONS = frozenset((
    "dual batch overlap with speculative decoding",
    "dual batch overlap with multimodal models",
    "dual batch overlap with hybrid models",
))


def dbo_bridge_enabled() -> bool:
    raw = os.environ.get(_ENV_FLAG, "0").strip().lower()
    if raw in ("0", "false", "off", ""):
        return False
    if raw in ("1", "true", "on"):
        return True
    raise ValueError(f"{_ENV_FLAG} must be 0 or 1")


def _hf_text_config(model_config):
    hf = getattr(model_config, "hf_text_config", None)
    if hf is None:
        hf_cfg = getattr(model_config, "hf_config", None)
        hf = getattr(hf_cfg, "text_config", hf_cfg)
    return hf


def is_admitted_dsv41_decode_dbo(vllm_config) -> bool:
    """Strict boundary check for DSV4.1 CT W4A8 Decode FULL Graph DBO."""
    if not dbo_bridge_enabled():
        return False
    if not getattr(vllm_config, "use_v2_model_runner", False):
        return False
    parallel = getattr(vllm_config, "parallel_config", None)
    model_config = getattr(vllm_config, "model_config", None)
    if parallel is None or model_config is None or not parallel.use_ubatching:
        return False
    if getattr(vllm_config, "lora_config", None) is not None:
        return False
    if getattr(vllm_config, "is_mm_encoder_only", False):
        return False
    if getattr(model_config, "is_encoder_decoder", False):
        return False
    if getattr(model_config, "architecture", None) != "DeepseekV41ForCausalLM":
        return False
    hf = _hf_text_config(model_config)
    if (
        getattr(hf, "hidden_size", None) != 5120
        or getattr(hf, "n_routed_experts", None) != 384
        or getattr(hf, "num_hidden_layers", None) != 40
    ):
        return False
    if (
        parallel.tensor_parallel_size != 1
        or parallel.pipeline_parallel_size != 1
        or parallel.prefill_context_parallel_size != 1
        or parallel.decode_context_parallel_size != 1
        or type(parallel.data_parallel_size) is not int
        or parallel.data_parallel_size <= 1
        or not parallel.enable_expert_parallel
        or parallel.all2all_backend != "deepep_low_latency"
        or parallel.enable_eplb
        or parallel.enable_elastic_ep
    ):
        return False
    kernel_config = getattr(vllm_config, "kernel_config", None)
    if kernel_config is not None:
        if getattr(kernel_config, "moe_backend", None) != "deep_gemm":
            return False
        if getattr(kernel_config, "monokernel", False):
            return False
    spec = getattr(vllm_config, "speculative_config", None)
    if spec is not None and getattr(spec, "method", None) != "dspark":
        return False
    compilation = getattr(vllm_config, "compilation_config", None)
    cg_mode = getattr(getattr(compilation, "cudagraph_mode", None), "name", None)
    if cg_mode == "PIECEWISE":
        return False
    return True


def merge_ubatch_outputs_nested(outputs, fallback):
    """Merge per-ubatch outputs including nested lists of aux hidden states."""
    if outputs and isinstance(outputs[0], tuple) and any(
        isinstance(part, list) for part in outputs[0]
    ):
        merged = []
        for parts in zip(*outputs):
            if isinstance(parts[0], list):
                merged.append([torch.cat(sub, dim=0) for sub in zip(*parts)])
            else:
                merged.append(torch.cat(parts, dim=0))
        return tuple(merged)
    return fallback(outputs)


def create_request_aligned_ubatch_slices(
    input_batch, num_ubatches: int, orig_create_slices, maybe_create_slices, ubatch_slice_cls
):
    """Align uniform multi-token decode splits to request boundaries.

    Even-request DSpark buckets (e.g. 12, 24, 36, 48..252 tokens at Q=6) already
    split on a request boundary at num_tokens // 2. Odd-request buckets (18, 30,
    42) would otherwise split one request across ubatches, breaking per-request
    lookback_token_ids for Engram. Aligning split_point to ceil(num_reqs/2) * Q
    keeps every uniform decode bucket straddle-free and DP-rank identical.
    """
    num_tokens_padded = input_batch.num_tokens_after_padding
    num_reqs_padded = input_batch.num_reqs_after_padding
    if (
        num_ubatches == 2
        and num_reqs_padded >= 2
        and num_tokens_padded > num_reqs_padded
        and num_tokens_padded % num_reqs_padded == 0
    ):
        q = num_tokens_padded // num_reqs_padded
        if (num_tokens_padded // 2) % q != 0:
            split_point = ((num_reqs_padded + 1) // 2) * q
            if 0 < split_point < num_tokens_padded:
                _, slices = maybe_create_slices(
                    True,
                    input_batch.num_scheduled_tokens,
                    num_tokens_padded,
                    num_reqs_padded,
                    num_ubatches,
                    split_point=split_point,
                )
                assert slices is not None
                return [
                    ubatch_slice_cls(
                        slice(
                            min(s.request_slice.start, max(input_batch.num_reqs - 1, 0)),
                            min(s.request_slice.stop, num_reqs_padded),
                        ),
                        s.token_slice,
                    )
                    for s in slices
                ]
    return orig_create_slices(input_batch, num_ubatches)


def slice_model_inputs_with_lookback(model_inputs, ubatch_slice, orig_slice_inputs):
    """Slice both per-token inputs and Engram's per-request lookback_token_ids."""
    sliced = orig_slice_inputs(model_inputs, ubatch_slice.token_slice)
    lookback = model_inputs.get("lookback_token_ids")
    if lookback is not None and isinstance(lookback, torch.Tensor):
        sliced["lookback_token_ids"] = lookback[ubatch_slice.request_slice]
    return sliced


def bind_engram_ubatch_staging(model) -> int:
    """Give each Engram module independent per-ubatch staging and prefetch events."""
    from vllm.models.deepseek_v41.common.engram import Engram
    from vllm.v1.worker.ubatching import dbo_current_ubatch_id, dbo_enabled

    bound = 0
    for module in model.modules():
        if not isinstance(module, Engram):
            continue
        if hasattr(module, "_hcu_dbo_staged_rows"):
            continue
        if getattr(module, "_batch", None) is not None:
            raise RuntimeError("HCU DSV4.1 DBO does not support EngramBatch MXFP8 staging")
        staged_slots = [module.staged_rows, torch.empty_like(module.staged_rows)]
        done_slots = (
            [module._prefetch_done, torch.cuda.Event()]
            if module._prefetch_done is not None
            else [None, None]
        )
        module._hcu_dbo_staged_rows = staged_slots
        module._hcu_dbo_prefetch_done = done_slots

        orig_prepare = module.prepare_embeddings
        orig_ready = module._ready_rows

        def _prepare_embeddings(hash_ids, _m=module, _slots=staged_slots, _dones=done_slots, _orig=orig_prepare):
            idx = dbo_current_ubatch_id() if dbo_enabled() else 0
            _m.staged_rows = _slots[idx]
            _m._prefetch_done = _dones[idx]
            return _orig(hash_ids)

        def _ready_rows(num_tokens, _m=module, _slots=staged_slots, _dones=done_slots, _orig=orig_ready):
            idx = dbo_current_ubatch_id() if dbo_enabled() else 0
            _m.staged_rows = _slots[idx]
            _m._prefetch_done = _dones[idx]
            return _orig(num_tokens)

        module.prepare_embeddings = _prepare_embeddings
        module._ready_rows = _ready_rows
        bound += 1

    if bound:
        _logger.info("HCU DSV4.1 DBO: bound per-ubatch Engram staging on %d layer(s)", bound)
    return bound


def _patch_vllm_config() -> None:
    from vllm.config.engram import EngramConfig, model_has_engram_layers
    from vllm.config.vllm import VllmConfig

    orig_engram = VllmConfig._resolve_and_verify_engram_config
    if not getattr(orig_engram, _MARKER, False):
        @functools.wraps(orig_engram)
        def wrapped_engram(self):
            if is_admitted_dsv41_decode_dbo(self):
                mc = self.model_config
                spec = self.speculative_config
                if spec is not None and mc is spec.draft_model_config:
                    mc = spec.target_model_config
                if self.engram_config is None:
                    if not model_has_engram_layers(mc):
                        return
                    self.engram_config = EngramConfig()
                self.engram_config.verify_model_config(mc)
                self.engram_config.resolve_dp_shared_memory(self.parallel_config)
                self.engram_config.verify_parallel_config(self.parallel_config)
                _logger.info(
                    "HCU DSV4.1 DBO: admitted Engram config under microbatching: %s",
                    self.engram_config,
                )
                return
            return orig_engram(self)

        setattr(wrapped_engram, _MARKER, True)
        VllmConfig._resolve_and_verify_engram_config = wrapped_engram

    orig_dbo = VllmConfig._get_dbo_unsupported_features
    if not getattr(orig_dbo, _MARKER, False):
        @functools.wraps(orig_dbo)
        def wrapped_dbo(self):
            unsupported = list(orig_dbo(self))
            if not unsupported or not is_admitted_dsv41_decode_dbo(self):
                return unsupported
            filtered = [reason for reason in unsupported if reason not in _ADMITTED_DBO_REASONS]
            if len(filtered) != len(unsupported):
                _logger.info(
                    "HCU DSV4.1 DBO: admitted V2 runner features %s",
                    [r for r in unsupported if r in _ADMITTED_DBO_REASONS],
                )
            return filtered

        setattr(wrapped_dbo, _MARKER, True)
        VllmConfig._get_dbo_unsupported_features = wrapped_dbo


def _patch_gpu_ubatch_utils() -> None:
    from vllm.v1.worker.gpu import ubatch_utils as gpu_ubatch
    from vllm.v1.worker.ubatch_utils import UBatchSlice, maybe_create_ubatch_slices

    orig_merge = gpu_ubatch.merge_ubatch_outputs
    if not getattr(orig_merge, _MARKER, False):
        @functools.wraps(orig_merge)
        def wrapped_merge(outputs):
            return merge_ubatch_outputs_nested(outputs, orig_merge)

        setattr(wrapped_merge, _MARKER, True)
        gpu_ubatch.merge_ubatch_outputs = wrapped_merge

    orig_create = gpu_ubatch.create_ubatch_slices
    if not getattr(orig_create, _MARKER, False):
        @functools.wraps(orig_create)
        def wrapped_create(input_batch, num_ubatches: int):
            if dbo_bridge_enabled():
                return create_request_aligned_ubatch_slices(
                    input_batch,
                    num_ubatches,
                    orig_create,
                    maybe_create_slices=maybe_create_ubatch_slices,
                    ubatch_slice_cls=UBatchSlice,
                )
            return orig_create(input_batch, num_ubatches)

        setattr(wrapped_create, _MARKER, True)
        gpu_ubatch.create_ubatch_slices = wrapped_create

    # Patch UBatchRunner.begin_capturable_run to pass request_slice when slicing lookback_token_ids.
    orig_begin = gpu_ubatch.UBatchRunner.begin_capturable_run
    orig_slice_inputs = gpu_ubatch.slice_model_inputs
    if not getattr(orig_begin, _MARKER, False):
        sig = tuple(inspect.signature(orig_begin).parameters)
        if sig[:4] != ("self", "model", "model_inputs", "ubatch_state"):
            raise RuntimeError(f"UBatchRunner.begin_capturable_run ABI changed: {sig}")

        @functools.wraps(orig_begin)
        def wrapped_begin(self, model, model_inputs, ubatch_state, for_capture=False):
            lookback = model_inputs.get("lookback_token_ids")
            if not dbo_bridge_enabled() or lookback is None or not isinstance(lookback, torch.Tensor):
                return orig_begin(self, model, model_inputs, ubatch_state, for_capture=for_capture)

            # Attach per-ubatch request slices onto a shallow copy keyed by token_slice
            # so the wrapped slice_model_inputs can slice lookback_token_ids cleanly.
            slice_map = {
                (s.token_slice.start, s.token_slice.stop): s.request_slice
                for s in ubatch_state.slices
            }
            tagged_inputs = dict(model_inputs)
            tagged_inputs["_hcu_dbo_req_slices"] = slice_map
            return orig_begin(self, model, tagged_inputs, ubatch_state, for_capture=for_capture)

        @functools.wraps(orig_slice_inputs)
        def wrapped_slice_inputs(model_inputs, token_slice):
            req_slices = model_inputs.get("_hcu_dbo_req_slices")
            if req_slices is None:
                return orig_slice_inputs(model_inputs, token_slice)
            clean_inputs = {k: v for k, v in model_inputs.items() if k != "_hcu_dbo_req_slices"}
            sliced = orig_slice_inputs(clean_inputs, token_slice)
            req_slice = req_slices.get((token_slice.start, token_slice.stop))
            lookback = clean_inputs.get("lookback_token_ids")
            if req_slice is not None and isinstance(lookback, torch.Tensor):
                sliced["lookback_token_ids"] = lookback[req_slice]
            return sliced

        setattr(wrapped_begin, _MARKER, True)
        setattr(wrapped_slice_inputs, _MARKER, True)
        gpu_ubatch.UBatchRunner.begin_capturable_run = wrapped_begin
        gpu_ubatch.slice_model_inputs = wrapped_slice_inputs


def install_decode_dbo_support() -> bool:
    """Install V2 DBO bridges when HCU_DSV41_DECODE_DBO=1 is set."""
    global _INSTALLED
    with _LOCK:
        if not dbo_bridge_enabled():
            return False
        if _INSTALLED:
            return True
        _patch_vllm_config()
        _patch_gpu_ubatch_utils()
        _INSTALLED = True
        _logger.info("HCU DSV4.1: V2 Decode FULL-graph DBO bridge installed")
        return True


__all__ = [
    "bind_engram_ubatch_staging",
    "create_request_aligned_ubatch_slices",
    "dbo_bridge_enabled",
    "install_decode_dbo_support",
    "is_admitted_dsv41_decode_dbo",
    "merge_ubatch_outputs_nested",
    "slice_model_inputs_with_lookback",
]
