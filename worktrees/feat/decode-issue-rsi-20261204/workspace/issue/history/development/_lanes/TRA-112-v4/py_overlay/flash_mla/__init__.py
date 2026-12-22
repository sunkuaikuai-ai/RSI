__version__ = "1.2.0"

import os
import torch

from . import cuda as _cuda
from . import _tra112_v4_flashmla as _tra112_v4_flashmla

_stock_sparse_decode_fwd = _cuda.sparse_decode_fwd
_opt_sparse_decode_fwd = _tra112_v4_flashmla.sparse_decode_fwd


def _tra112_v4_sparse_decode_fwd(
    q, kv, indices, topk_length=None, attn_sink=None,
    tile_scheduler_metadata=None, num_splits=None,
    extra_kv=None, extra_indices=None, extra_topk_length=None,
    d_v=512, sm_scale=0.0, v=None, q_scale=None, k_scale=None, v_scale=None, p_scale=None,
):
    if (q.ndim == 4 and q.shape[2] == 64 and q.shape[3] == 512 and d_v == 512
            and kv.ndim == 4 and kv.shape[3] == 584
            and kv.dtype in (torch.float8_e4m3fn, torch.int8, torch.uint8)
            and v is None):
        return _opt_sparse_decode_fwd(
            q, kv, indices, topk_length, attn_sink,
            tile_scheduler_metadata, num_splits,
            extra_kv, extra_indices, extra_topk_length,
            d_v, sm_scale, v, q_scale, k_scale, v_scale, p_scale,
        )
    return _stock_sparse_decode_fwd(
        q, kv, indices, topk_length, attn_sink,
        tile_scheduler_metadata, num_splits,
        extra_kv, extra_indices, extra_topk_length,
        d_v, sm_scale, v, q_scale, k_scale, v_scale, p_scale,
    )


_tra112_v4_sparse_decode_fwd._tra112_v4_overlay = True
_cuda.sparse_decode_fwd = _tra112_v4_sparse_decode_fwd
_cuda.TRA112_V4_FLASHMLA = True

from flash_mla.flash_mla_interface import (
    get_mla_metadata,
    flash_mla_with_kvcache,
    flash_mla_sparse_fwd,
    get_mla_decoding_metadata_dense_fp8,
    flash_mla_with_kvcache_quantization,
    flash_mla_with_kvcache_q_nope_pe,
    flash_mla_with_kvcache_quantization_q_nope_pe,
    flash_mla_with_kvcache_fp8,
    flash_mla_with_kvcache_fp8_with_cat
)

from flash_mla.msa_interface import (
    expand_kv_block_indexes_to_token_indices,
    msa128_stage1_page_max,
    msa128_stage2_topk_select,
    msa128_expand_block_indexes,
    msa128_kv_to_kernel_layout,
    prepare_msa128_sparse_token_indices,
    apply_msa_sparse_token_masks,
    remap_logical_tokens_through_page_table,
    packed_q_batch_ids_and_pos,
    build_msa128_page_table_from_kv_indices,
)

__all__ = [
    "get_mla_metadata",
    "flash_mla_with_kvcache",
    "flash_mla_sparse_fwd",
    "get_mla_decoding_metadata_dense_fp8",
    "flash_mla_with_kvcache_quantization",
    "flash_mla_with_kvcache_q_nope_pe",
    "flash_mla_with_kvcache_quantization_q_nope_pe",
    "flash_mla_with_kvcache_fp8",
    "flash_mla_with_kvcache_fp8_with_cat",
    "expand_kv_block_indexes_to_token_indices",
    "msa128_stage1_page_max",
    "msa128_stage2_topk_select",
    "msa128_expand_block_indexes",
    "msa128_kv_to_kernel_layout",
    "prepare_msa128_sparse_token_indices",
    "apply_msa_sparse_token_masks",
    "remap_logical_tokens_through_page_table",
    "packed_q_batch_ids_and_pos",
    "build_msa128_page_table_from_kv_indices",
]

FLASH_MLA_ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
os.environ["FLASH_MLA_ROOT_DIR"] = FLASH_MLA_ROOT_DIR + "/asm/"
