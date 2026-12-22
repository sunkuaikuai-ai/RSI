# SPDX-License-Identifier: Apache-2.0
"""Single-launch SWA decode metadata for the owned V4.1 gfx938 attention."""
from functools import cache, cached_property
from hashlib import sha256
from pathlib import Path
from types import FunctionType

import torch
from vllm.models.deepseek_v41.amd import rocm

from .environment import fp8_fusions_enabled


@cache
def _decode_build():
    # This Core build already has the Triton implementation for gfx942.
    # Give the reviewed function a private architecture selector so other
    # consumers keep their own monokernel policy and capacity limit.
    try:
        from vllm.models.deepseek_v41.amd.ops import swa_decode_meta as meta
        digest = sha256(Path(meta.__file__).read_bytes()).hexdigest()
    except (ImportError, OSError, TypeError):
        return None
    if digest != '852cc5bc7f6fabef5bb55102f9192cea09d58538e87092964cfec1166052c7f7':
        return None
    native = meta.build
    return FunctionType(native.__code__, dict(native.__globals__, enabled=lambda: True, MAX_ROWS=48),
                        native.__name__, native.__defaults__, native.__closure__)


class DecodeBuilder(rocm.DeepseekV41ROCMAiterSparseSWAMetadataBuilder):
    @cached_property
    def _hcu_fused_swa(self):
        device = torch.device(self.device)
        if (self.pcp_size == 1 and self.window_size == 128 and device.type == 'cuda'
                and fp8_fusions_enabled()
                and torch.cuda.get_device_properties(device).gcnArchName.split(':')[0] == 'gfx938'):
            return _decode_build()
        return None

    def build(self, common_prefix_len, common_attn_metadata, fast_build=False, replay_start=None):
        cam = common_attn_metadata
        if (self._hcu_fused_swa is not None and cam.max_query_len <= self.decode_threshold
                and 0 < cam.num_actual_tokens <= 48
                and not self.max_image_tokens and not cam.mm_req_doc_ranges
                and (cam.causal or (cam.num_actual_tokens <= 12
                                    and self.noncausal_index_width <= 134
                                    and self.decode_swa_indices_noncausal is not None))):
            result = self._hcu_fused_swa(self, common_prefix_len, cam, fast_build, replay_start,
                                         rocm.DeepseekV41ROCMAiterSparseSWAMetadata)
            if result is not None:
                return result
        return super().build(common_prefix_len, cam, fast_build, replay_start)


class DecodeSwaBackend(rocm.DeepseekV41ROCMAiterSparseSWABackend):
    @staticmethod
    def get_builder_cls():
        return DecodeBuilder


def bind_draft_swa(attention):
    """Select the decode builder on the native instance before cache discovery."""
    from vllm.v1.attention.backends.mla.sparse_swa import DeepseekV4SWACache

    if type(attention) is not rocm.DeepseekV41ROCMAiterMLAAttention or attention.use_pcp:
        return
    cache_layer = attention.swa_cache_layer
    if (type(cache_layer) is DeepseekV4SWACache
            and cache_layer.get_attn_backend() is rocm.DeepseekV41ROCMAiterSparseSWABackend):
        cache_layer.backend_cls = DecodeSwaBackend
