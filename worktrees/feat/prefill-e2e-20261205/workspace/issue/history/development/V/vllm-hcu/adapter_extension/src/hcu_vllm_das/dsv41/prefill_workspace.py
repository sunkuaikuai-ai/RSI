# SPDX-License-Identifier: Apache-2.0
"""Reuse one KV source's prepared BF16 rows across its consecutive PCP layers."""
import copy
from contextvars import ContextVar
from functools import cache
from types import FunctionType

import torch
from vllm.forward_context import get_forward_context
from vllm.models.deepseek_v41.amd import rocm
from vllm.triton_utils import tl, triton

from ..dsa_prefill_pages import active_prefill_pages

# A rank keeps only the current source and the current scheduler step.
_BUDGET = 768 * 1024**2
_scope = ContextVar('dsv41_prepared_kv', default=None)


def trim_empty_edges(plan, offsets):
    """Drop segments with no queries without splitting a live sparse-attention call."""
    result = []
    for start, end, compressed, width in plan:
        while start < end and offsets[start] == offsets[start + 1]:
            start += 1
        while start < end and offsets[end] == offsets[end - 1]:
            end -= 1
        if start < end:
            result.append((start, end, compressed, width))
    return result


class _Source:
    def __init__(self, prefix, tensor, ctx):
        self.prefix = prefix
        self.tensor = tensor
        self.context = ctx
        self.buffers = {}
        self.used = 0


class _ChunkReads:
    def __init__(self, source, lengths, ratio):
        self.source = source
        self.lengths = lengths
        self.ratio = ratio
        self.buffer = None
        self.chunks = ()
        self.index = 0


def _gather(out, k_cache, seq_lens, gather_lens, block_table, block_size, offset,
            use_fnuz=False, max_gather_len=None):
    state = _scope.get()
    original = rocm.dequantize_and_gather_k_cache
    if gather_lens is None and offset == 0 and not use_fnuz and max_gather_len is not None:
        start, end, _, _ = state.chunks[state.index]
        state.index += 1
        source = state.source
        key = (block_table.data_ptr(), block_table.stride(), tuple(block_table.shape),
               state.lengths[start:end], state.ratio, tuple(out.shape), block_size)
        entry = source.buffers.get(key)
        if entry is not None:
            state.buffer = entry[0]
            return
        size = out.numel() * out.element_size()
        if size <= _BUDGET - source.used:
            try:
                buf = torch.empty_like(out, memory_format=torch.contiguous_format)
            except torch.OutOfMemoryError:
                buf = None
            if buf is not None:
                original(buf, k_cache, seq_lens, gather_lens, block_table, block_size,
                         offset, use_fnuz, max_gather_len)
                # Retain the block-table view while its address identifies the layout.
                source.buffers[key] = (buf, block_table)
                source.used += size
                state.buffer = buf
                return
        state.buffer = None
    target = state.buffer if state.buffer is not None else out
    return original(target, k_cache, seq_lens, gather_lens, block_table, block_size,
                    offset, use_fnuz, max_gather_len)


def _attention(*args, **kwargs):
    state = _scope.get()
    if state.buffer is not None:
        kwargs['kv'] = state.buffer.view(-1, 1, state.buffer.shape[-1])
    return rocm.rocm_sparse_attn_prefill(*args, **kwargs)

@cache
def _native_reader():
    # Specialize only the owned call site. Other consumers of the Core gather
    # continue to receive a fully initialized dense output buffer.
    native = rocm.DeepseekV41ROCMAiterMLAAttention._forward_prefill
    names = set(native.__code__.co_names)
    if not {'get_prefill_chunk_plan', 'dequantize_and_gather_k_cache', 'rocm_sparse_attn_prefill'} <= names:
        return None
    bindings = dict(native.__globals__, dequantize_and_gather_k_cache=_gather,
                    rocm_sparse_attn_prefill=_attention)
    return FunctionType(native.__code__, bindings, native.__name__, native.__defaults__, native.__closure__)


class _SelectorBatch:
    budget = 16 * 1024**2

    def __init__(self, context, source, metadata, topk, stream, layer_id):
        self.context = context
        self.source = source
        self.metadata = metadata
        self.topk = topk
        self.stream = stream
        self.layer_id = layer_id
        self.chunks = {}
        self.bytes = 0


@cache
def _selector_context():
    return ContextVar('dsv41_prefill_selectors', default=None)


def _reused_prefill_selectors():
    """Witness a skipped fill and selector launch."""


def _combine_selectors(topk_indices, query_start_loc, seq_lens, gather_lens,
                       window_size, compress_ratio, topk, M, N):
    from vllm.models.deepseek_v41.common.ops.cache_utils import combine_topk_swa_indices

    batch = _selector_context().get()
    # The admitted Core reader slices all four inputs from the same metadata
    # and the shared indexer's published buffer. Offsets identify each chunk.
    key = (query_start_loc.storage_offset(), seq_lens.storage_offset(),
           gather_lens.storage_offset(), topk_indices.storage_offset(),
           seq_lens.numel(), topk_indices.shape, window_size, compress_ratio, topk, M, N)
    if key in batch.chunks:
        _reused_prefill_selectors()
        return batch.chunks[key]
    selectors = _try_full_width_selectors(
        topk_indices, query_start_loc, seq_lens, gather_lens,
        window_size, compress_ratio, topk, M, N)
    if selectors is None:
        selectors = combine_topk_swa_indices(
            topk_indices, query_start_loc, seq_lens, gather_lens,
            window_size, compress_ratio, topk, M, N)
    indices, lengths = selectors
    size = (indices.numel() + lengths.numel()) * indices.element_size()
    if indices.numel() and size <= batch.budget - batch.bytes:
        batch.chunks[key] = (indices, lengths)
        batch.bytes += size
    return indices, lengths


@cache
def _selector_reader(native):
    bindings = dict(native.__globals__, combine_topk_swa_indices=_combine_selectors)
    return FunctionType(native.__code__, bindings, native.__name__, native.__defaults__, native.__closure__)


@cache
def _selector_device(device):
    return (device.type == 'cuda' and torch.version.hip is not None
            and torch.cuda.get_device_properties(device).gcnArchName.split(':', 1)[0] == 'gfx938')


def _selector_batch(layer, stock, pages, q, compressed, metadata, swa_metadata, mxfp8_out):
    if pages is None:
        return None
    if layer.is_index_source:
        # The indexer can write through a kernel without bumping Tensor._version.
        pages.prefill_selectors = None
    if (compressed is None or metadata is None or mxfp8_out is not None
            or layer._use_aiter_sparse_mla or not layer.use_pcp
            or swa_metadata.num_decodes or swa_metadata.num_prefill_tokens <= 0
            or q.ndim != 3 or q.shape[1:] != (64, 512) or q.dtype != torch.bfloat16
            or not _selector_device(q.device) or torch.cuda.is_current_stream_capturing()):
        return None

    from hcu_adapter.bridges import vllm_flashmla
    from vllm.models.deepseek_v41.common.ops.cache_utils import combine_topk_swa_indices

    native = getattr(stock, '__func__', None)
    if (native is not rocm.DeepseekV41ROCMAiterMLAAttention._forward_prefill
            or native.__globals__.get('combine_topk_swa_indices') is not combine_topk_swa_indices
            or type(swa_metadata) is not rocm.DeepseekV41ROCMAiterSparseSWAMetadata
            or getattr(vllm_flashmla._publication, 'replacement', None) is not rocm.rocm_sparse_attn_prefill):
        return None

    context = get_forward_context()
    stream = torch.cuda.current_stream(q.device)
    source = layer._index_source_prefix
    topk = layer.topk_indices_buffer
    batch = getattr(pages, 'prefill_selectors', None)
    if layer.is_index_source and source == layer.prefix and topk is not None:
        batch = pages.prefill_selectors = _SelectorBatch(
            context, source, swa_metadata, topk, stream, layer.layer_id)
        return batch
    if (batch is not None and batch.context is context and batch.source == source
            and batch.metadata is swa_metadata and batch.topk is topk
            and batch.stream == stream and batch.layer_id < layer.layer_id):
        batch.layer_id = layer.layer_id
        return batch
    # A replay view or a nonmonotonic visit cannot inherit this publication.
    pages.prefill_selectors = None
    return None


def layer_split_prefill(layer, stock, q, positions, compressed, swa, output,
                        metadata, swa_metadata, mxfp8_out):
    batch = _selector_batch(layer, stock, active_prefill_pages(), q, compressed,
                            metadata, swa_metadata, mxfp8_out)
    scope = _selector_context()
    token = scope.set(batch) if batch is not None or scope.get() is not None else None
    try:
        if try_prepared_prefill(layer, q, positions, compressed, swa, output,
                                metadata, swa_metadata, mxfp8_out):
            return
        if batch is not None:
            return _selector_reader(stock.__func__)(
                layer, q, positions, compressed, swa, output, metadata, swa_metadata, mxfp8_out)
        return stock(q, positions, compressed, swa, output, metadata, swa_metadata, mxfp8_out)
    finally:
        if token is not None:
            scope.reset(token)


def try_prepared_prefill(layer, q, positions, compressed, swa, output, metadata, swa_metadata, mxfp8_out):
    pages = active_prefill_pages()
    if (pages is None or not pages.complete_prompts or not pages.has_cached_prefix
            or compressed is None or metadata is None or layer._use_aiter_sparse_mla
            or mxfp8_out is not None or swa_metadata.num_prefill_tokens <= 0):
        return False
    native = _native_reader()
    if native is None:
        return False
    if _selector_context().get() is not None:
        native = _selector_reader(native)
    ctx = get_forward_context().attn_metadata
    prefix = layer.compressed_cache_prefix
    old = getattr(pages, 'prepared_kv_source', None)
    if (old is None or layer.is_kv_source or old.context is not ctx
            or old.prefix != prefix or old.tensor.data_ptr() != compressed.data_ptr()):
        old = pages.prepared_kv_source = _Source(prefix, compressed, ctx)
    lengths = tuple(swa_metadata.prefill_seq_lens_cpu.tolist())
    state = _ChunkReads(old, lengths, layer.compress_ratio)
    first = swa_metadata.num_decodes
    offsets = swa_metadata.query_start_loc_cpu[first:first + len(lengths) + 1].tolist()
    local = copy.copy(swa_metadata)
    def plan(**kwargs):
        chunks = trim_empty_edges(swa_metadata.get_prefill_chunk_plan(**kwargs), offsets)
        state.chunks = chunks
        return chunks
    local.get_prefill_chunk_plan = plan
    token = _scope.set(state)
    try:
        native(layer, q, positions, compressed, swa, output, metadata, local, mxfp8_out)
    finally:
        _scope.reset(token)
    return True


@triton.jit(do_not_specialize=['num_tokens', 'M', 'N'])
def _combine_topk_swa_full_width(
    topk_ptr, starts_ptr, seq_ptr, gather_ptr, indices_ptr, lens_ptr,
    num_tokens, M, N, COMPRESS_RATIO: tl.constexpr,
):
    # Full-width write from SGLang ebe659200, via Plugin 99f01a8.
    req = tl.program_id(0)
    base = tl.load(starts_ptr)
    start = tl.load(starts_ptr + req) - base
    end = tl.load(starts_ptr + req + 1) - base
    seq = tl.load(seq_ptr + req)
    gather_start = seq - tl.load(gather_ptr + req)
    columns = tl.arange(0, 1024)
    req_base = M * req
    for row in range(start + tl.program_id(1), end, tl.num_programs(1)):
        if (row >= 0) & (row < num_tokens):
            pos = seq - (end - row)
            topk_len = tl.maximum(0, tl.minimum((pos + 1) // COMPRESS_RATIO, 512))
            candidates = tl.load(topk_ptr + row * 512 + columns,
                                 mask=columns < topk_len, other=-1)
            valid = (candidates >= 0) & (candidates < N)
            indices = tl.where(valid, req_base + candidates, -1)
            swa_start = tl.maximum(tl.maximum(pos - 127, 0), gather_start)
            swa_len = tl.maximum(0, pos - swa_start + 1)
            swa_column = columns - topk_len
            swa_valid = (swa_column >= 0) & (swa_column < swa_len)
            indices = tl.where(swa_valid, req_base + N + swa_start - gather_start + swa_column,
                               indices)
            tl.store(indices_ptr + row * 640 + columns, indices, mask=columns < 640)
            tl.store(lens_ptr + row, topk_len + swa_len)


def _try_full_width_selectors(topk_indices, query_start_loc, seq_lens, gather_lens,
                              window_size, compress_ratio, topk, M, N):
    from ..dsa_cache_layer_split import layer_split_state

    # LayerSplit records state only for its validated eager topology.
    state = layer_split_state()
    rows, requests = topk_indices.shape[0], seq_lens.numel()
    if (state is None or state[0] != 8 or not rows or not requests
            or (topk, window_size) != (512, 128) or compress_ratio not in (1, 2)
            or topk_indices.shape != (rows, 512) or query_start_loc.shape != (requests + 1,)
            or seq_lens.shape != (requests,) or gather_lens.shape != (requests,)
            or any(t.dtype != torch.int32 or t.device != topk_indices.device or not t.is_contiguous()
                   for t in (topk_indices, query_start_loc, seq_lens, gather_lens))):
        return None
    indices = torch.empty((rows, 640), dtype=torch.int32, device=topk_indices.device)
    lengths = torch.empty(rows, dtype=torch.int32, device=topk_indices.device)
    # The admitted R reader slices these offsets and the top-k rows from one chunk.
    _combine_topk_swa_full_width[(requests, 256)](
        topk_indices, query_start_loc, seq_lens, gather_lens, indices, lengths,
        rows, M, N, compress_ratio,
    )
    return indices, lengths
