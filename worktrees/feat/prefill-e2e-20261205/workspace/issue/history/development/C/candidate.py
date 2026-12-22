# SPDX-License-Identifier: Apache-2.0
"""DSV4.1 ROCm KV gather fixes and prefill fast paths."""

import torch
from vllm.triton_utils import tl, triton

_CACHE_POINTER = 'k_cache_ptr'


def install():
    from vllm.models.deepseek_v41.common.ops import cache_utils

    kernel = cache_utils._dequantize_and_gather_k_one_pass_kernel
    triton = cache_utils.triton
    if (not isinstance(kernel, triton.runtime.JITFunction)
            or _CACHE_POINTER not in kernel.arg_names):
        raise RuntimeError('DSV4.1 ROCm KV gather has an incompatible Triton signature')

    pointer_index = kernel.arg_names.index(_CACHE_POINTER)
    if kernel.params[pointer_index].do_not_specialize:
        return False

    # ROCm can narrow the explicit int64 page offset to int32 when the
    # cache pointer is specialized for buffer loads. Only opt out for
    # this pointer so unrelated kernels keep their normal compilation.
    cache_utils._dequantize_and_gather_k_one_pass_kernel = triton.jit(
        kernel.fn,
        version=kernel.version,
        do_not_specialize=(*kernel.do_not_specialize, _CACHE_POINTER),
        do_not_specialize_on_alignment=kernel.do_not_specialize_on_alignment,
        debug=kernel.debug,
        noinline=kernel.noinline,
        launch_metadata=kernel.launch_metadata,
    )
    return True


@triton.jit(do_not_specialize=['cache', 'out', 'width'])
def _page_tiled_prefill_gather_kernel(
    out, cache, lengths, table, width, table_stride, page_stride: tl.constexpr,
    page_size: tl.constexpr, tile_rows: tl.constexpr,
):
    batch = tl.program_id(1)
    start = tl.program_id(0) * tile_rows
    length = tl.load(lengths + batch)
    if start < length:
        # A tile fits inside one page. Share the dependent page lookup across
        # its rows and keep the physical byte offset wide on large pools.
        block = tl.load(table + batch * table_stride + start // page_size)
        page = cache + block.to(tl.int64) * page_stride
        rows = start + tl.arange(0, tile_rows)
        slots = rows % page_size
        live = rows < length

        data = page + slots * 576
        cols = tl.arange(0, 512)
        fp8_live = live[:, None] & (cols < 448)[None, :]
        raw = tl.load(data[:, None] + cols[None, :], fp8_live, other=0)
        fp8 = raw.to(tl.float8e4nv, bitcast=True).to(tl.float32)
        scale_cols = tl.arange(0, 8)
        scale_data = page + page_size * 576 + slots * 8
        encoded = tl.load(scale_data[:, None] + scale_cols[None, :],
                          live[:, None] & (scale_cols < 7)[None, :], other=127)
        scales = tl.exp2(encoded.to(tl.float32) - 127.0)
        values = tl.reshape(fp8, (tile_rows, 8, 64)) * scales[:, :, None]

        dest = out + (batch.to(tl.int64) * width + rows) * 512
        tl.store(dest[:, None] + cols[None, :],
                 tl.reshape(values, (tile_rows, 512)).to(tl.bfloat16), fp8_live)
        tail = tl.arange(0, 64)
        bf16_data = (data + 448).to(tl.pointer_type(tl.bfloat16))
        bf16 = tl.load(bf16_data[:, None] + tail[None, :], live[:, None], other=0)
        tl.store(dest[:, None] + 448 + tail[None, :], bf16, live[:, None])


def _launch_page_tiled_prefill_gather(out, cache, lengths, table, page_size):
    width = out.shape[1]
    tile_rows = 16
    # The Core workspace covers every live row. The optional max_gather_len
    # on the stock dispatcher is a launch hint, so it must not truncate reads.
    tiles = triton.cdiv(min(width, table.shape[1] * page_size), tile_rows)
    _page_tiled_prefill_gather_kernel[(tiles, lengths.numel())](
        out, cache, lengths, table, width, table.stride(0), cache.stride(0),
        page_size, tile_rows, num_warps=4,
    )


def _can_page_tile_prefill_gather(out, cache, lengths, table, page_size, max_len):
    if (max_len < 512 or page_size < 16 or page_size & (page_size - 1)
            or cache.ndim != 3 or cache.shape[1:] != (page_size, 584)
            or cache.dtype != torch.uint8 or not cache.is_cuda
            or cache.stride(1) != 584 or cache.stride(2) != 1
            or cache.stride(0) < page_size * 584 or cache.stride(0) % 2
            or cache.storage_offset() % 2
            or lengths.ndim != 1 or lengths.numel() == 0
            or lengths.dtype != torch.int32 or not lengths.is_contiguous()
            or out.ndim != 3 or out.shape[0] != lengths.numel() or out.shape[2] != 512
            or out.dtype != torch.bfloat16 or not out.is_contiguous()
            or out.shape[1] < max_len
            or table.ndim != 2 or table.shape[0] < lengths.numel()
            or table.dtype != torch.int32 or not table.is_contiguous()
            or table.shape[1] * page_size < max_len
            or any(t.device != cache.device for t in (out, lengths, table))):
        return False

    from hcu_adapter.kernels.indexer_topk_post_triton import _supported_device

    return _supported_device(cache.device.index)


def install_compressed_prefill_gather():
    from functools import wraps

    from vllm.models.deepseek_v41.amd import rocm

    from ..adapter_api import optional_adapter_module
    from ..dsa_prefill_pages import active_prefill_pages

    original = rocm.dequantize_and_gather_k_cache
    if getattr(original, '_hcu_tiled_prefill', False):
        return
    module = optional_adapter_module('hcu_adapter.kernels.dsv41_prefill_kv_gather_triton')
    if module is None:
        return

    @wraps(original)
    def gather(out, k_cache, seq_lens, gather_lens, block_table, block_size, offset,
               use_fnuz=False, max_gather_len=None):
        if gather_lens is None and not use_fnuz and max_gather_len is not None:
            pages = active_prefill_pages()
            if (pages is not None and pages.has_cached_prefix
                    and module.try_gather_compressed_prefill(
                        out, k_cache, seq_lens, block_table, block_size, offset, max_gather_len)):
                return
            if offset == 0 and _can_page_tile_prefill_gather(
                    out, k_cache, seq_lens, block_table, block_size, max_gather_len):
                _launch_page_tiled_prefill_gather(
                    out, k_cache, seq_lens, block_table, block_size)
                return
        return original(out, k_cache, seq_lens, gather_lens, block_table, block_size,
                        offset, use_fnuz, max_gather_len)

    gather._hcu_tiled_prefill = True
    rocm.dequantize_and_gather_k_cache = gather
