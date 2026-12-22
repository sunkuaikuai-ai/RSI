# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Build the BF16 prefill query used by the FP4 indexer."""
import torch
from vllm.triton_utils import tl, triton

from .environment import _flag
from .fp4_indexer_lightop import rotate_bf16 as _eager_rotate


@triton.jit
def _rotate_query(Q, Pos, CS, Out):
    token = tl.program_id(0)
    heads = tl.program_id(1) * 8 + tl.arange(0, 8)
    pairs = tl.arange(0, 32)
    base = (token * 32 + heads[:, None]) * 128
    prefix = base + tl.arange(0, 64)[None, :]
    tl.store(Out + prefix, tl.load(Q + prefix))

    # forward_q has already consumed these same valid positions in the packed
    # query kernel. Keep address arithmetic wide for long-context RoPE tables.
    pos = tl.load(Pos + token).to(tl.int64)
    cos = tl.load(CS + pos * 64 + pairs).to(tl.float32)
    sin = tl.load(CS + pos * 64 + 32 + pairs).to(tl.float32)
    rotary = base + 64 + 2 * pairs[None, :]
    even = tl.load(Q + rotary).to(tl.float32)
    odd = tl.load(Q + rotary + 1).to(tl.float32)
    tl.store(Out + rotary, even * cos[None, :] - odd * sin[None, :])
    tl.store(Out + rotary + 1, odd * cos[None, :] + even * sin[None, :])


def rotate_bf16(q, positions, rope):
    if (not _flag('VLLM_HCU_FUSED_FP4_QUERY_ROPE', default=True)
            or not q.is_cuda or not torch.version.hip or q.dtype != torch.bfloat16
            or q.ndim != 3 or q.shape[1:] != (32, 128) or not q.is_contiguous()
            or not 512 <= q.shape[0] <= 4096
            or rope.ndim != 2 or rope.shape[1] != 64 or not rope.is_contiguous()
            or rope.dtype not in (torch.float32, torch.bfloat16)
            or positions.shape != (q.shape[0],) or not positions.is_contiguous()
            or positions.dtype not in (torch.int32, torch.int64)
            or positions.device != q.device or rope.device != q.device
            or (torch.is_grad_enabled() and (q.requires_grad or rope.requires_grad))):
        return _eager_rotate(q, positions, rope)

    out = torch.empty_like(q)
    with torch.cuda.device(q.device):
        # The reference rounds four FP32 products before adding/subtracting.
        _rotate_query[(q.shape[0], 4)](
            q, positions, rope, out, num_warps=4, enable_fp_fusion=False)
    return out
