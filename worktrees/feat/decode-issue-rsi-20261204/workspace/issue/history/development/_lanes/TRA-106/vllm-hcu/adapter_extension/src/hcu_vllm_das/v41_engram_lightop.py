# SPDX-License-Identifier: Apache-2.0
"""Optional LightOp lookup for a local FP8 Engram head shard."""
import os
from types import MethodType

import torch


_ENV = "HCU_DSV41_TRA106_ENGRAM"


def tra106_engram_enabled():
    return os.getenv(_ENV, "0") == "1"


def gather_owned_into(gather, ids, weight, scales, row_start, row_end, out):
    # Raw addresses come from live device tensors or Core's registered UVA
    # views. Keep the persistent output buffer consumed by the Engram graph.
    out.copy_(gather(ids, weight.data_ptr(), scales.data_ptr(), row_start, row_end))


def _lookup(table, indices, out, background=False):
    fallback = table._hcu_tra106_native_lookup
    if torch.compiler.is_compiling() or not tra106_engram_enabled():
        return fallback(indices, out, background=background)

    from vllm.models.deepseek_v41.common.engram import _engram_lookup_thresholds

    start = table.head_start
    end = start + table.part_n_hash_cols
    if indices.ndim != 2:
        return fallback(indices, out, background=background)
    rows = indices.shape[0]
    if (indices.stride(1) != 1
            or indices.dtype not in (torch.int32, torch.int64) or not indices.is_cuda
            or not 0 < rows <= 252 * table.dp_size or end > indices.shape[1]
            or end > table.n_hash_cols or out.shape != (rows, end - start, 256)
            or out.device != indices.device or out.dtype != torch.bfloat16
            or not out.is_contiguous() or table.peer_rows or table.dp_shared_memory):
        return fallback(indices, out, background=background)
    sort_min_rows, _ = _engram_lookup_thresholds(indices.device)
    if (table.cpu_offload and table._packed is None and sort_min_rows is not None
            and rows * (end - start) >= sort_min_rows):
        return fallback(indices, out, background=background)

    weight, scales = table._storage()
    low, high = table.vocab_start_idx, table.vocab_end_idx
    if (weight.device != indices.device or scales.device != indices.device
            or weight.shape != (high - low, 256) or scales.shape != (high - low, 8)
            or weight.dtype != torch.float8_e4m3fn or scales.dtype != torch.uint8
            or not weight.is_contiguous() or not scales.is_contiguous()
            or not 0 <= low < high or weight.data_ptr() % 16):
        return fallback(indices, out, background=background)
    gather_owned_into(table._hcu_tra106_gather, indices[:, start:end], weight, scales,
                      low, high, out)


def bind_tra106_engram(engram):
    if engram is None or os.getenv(_ENV) not in ("armed", "1"):
        return
    from vllm.models.deepseek_v41.common.engram import ParallelEngramEmbedding

    table = engram.embed_tokens
    device = engram.staged_rows.device
    if (type(table) is not ParallelEngramEmbedding
            or getattr(table.lookup, "__func__", None) is not ParallelEngramEmbedding.lookup
            or (table.dim, table.block_size) != (256, 32)
            or device.type != "cuda" or torch.version.hip is None
            or torch.cuda.get_device_properties(device).gcnArchName.split(":")[0] != "gfx938"):
        return
    try:
        from lightop import op
    except (ImportError, OSError):
        return
    gather = getattr(op, "engram_gather_owned_fp8", None)
    if callable(gather):
        table._hcu_tra106_gather = gather
        table._hcu_tra106_native_lookup = table.lookup
        table.lookup = MethodType(_lookup, table)
