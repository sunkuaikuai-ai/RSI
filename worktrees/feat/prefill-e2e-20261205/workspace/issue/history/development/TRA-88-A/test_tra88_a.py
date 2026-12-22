#!/usr/bin/env python3
"""Compare stock QKV-A preparation with the candidate before the deployed insert."""
import json
import os
from statistics import median
from types import SimpleNamespace

import torch
from hcu_adapter import rms_int8_scope
from hcu_vllm_das.v41_pcp_layer_split import LayerSplitAttentionMixin
from vllm import _custom_ops
from vllm.models.deepseek_v41.amd.rocm import DeepseekV41ROCMAiterMLAAttention

class Candidate(LayerSplitAttentionMixin, DeepseekV41ROCMAiterMLAAttention):
    pass

def elapsed(call, pool):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for packed in pool:
        call(packed)
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / len(pool)

@torch.inference_mode()
def main():
    assert torch.cuda.device_count() == 1
    print(torch.ops._C.fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert.default._schema,
          flush=True)
    device = "cuda"
    bf16 = torch.bfloat16
    rank, heads, dim = 1280, 64, 512
    block = 64
    torch.manual_seed(42)
    layer = Candidate.__new__(Candidate)
    torch.nn.Module.__init__(layer)
    layer.q_lora_rank, layer.head_dim, layer.eps = rank, dim, 1e-6
    layer._can_fuse_query_quant = False
    layer._wq_b_uses_aiter_block_scaled = False
    layer.q_norm = SimpleNamespace(weight=1 + 0.05 * torch.randn(rank, device=device, dtype=bf16))
    layer.kv_norm = SimpleNamespace(weight=1 + 0.05 * torch.randn(dim, device=device, dtype=bf16))
    q_width = heads * dim
    index_width = heads * 128
    weights = [torch.randint(-32, 33, (width, rank), device=device, dtype=torch.int8).T
               for width in (q_width, index_width)]
    scales = [torch.full((width, 1), 0.002, device=device, dtype=torch.float32)
              for width in (q_width, index_width)]
    insert = torch.ops._C.fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert
    int8_mm = torch.ops.vllm.int8_scaled_mm_func
    gate = "HCU_DSV41_MLA_QKV_A_FUSED_QUANT"
    for workload, rows in (("4K", 512), ("4K", 832), ("4K", 4096),
                           ("64K", 4096), ("64K", 6656)):
        pos = torch.arange(rows, device=device, dtype=torch.int64)
        slots = pos.clone()
        angles = pos[:, None].float() * torch.linspace(0.002, 0.2, 32, device=device)
        rope = torch.cat((angles.cos(), angles.sin()), dim=1)
        mxfp8 = os.environ.get("TRA88_TEST_MXFP8", "0") == "1"
        record, alignment = (528, 512) if mxfp8 else (584, 576)
        block_bytes = ((block * record + alignment - 1) // alignment) * alignment
        cache = torch.zeros(((rows + block - 1) // block, block_bytes),
                            device=device, dtype=torch.uint8)
        fixed_q = torch.randn((rows, heads, dim), dtype=bf16, device=device) * 0.1
        packed = torch.randn((rows, rank + dim), device=device, dtype=bf16)

        def pipeline(value, fused, projections):
            with rms_int8_scope.attention_norm_scope():
                qr, qr_scale, kv = layer._split_qkv_and_norm(value)
                assert qr_scale is None and kv.is_contiguous()
                pair = rms_int8_scope.lookup(qr)
                if fused:
                    assert pair is not None
                    q_pair = idx_pair = pair
                else:
                    assert pair is None
                    q_pair = _custom_ops.scaled_int8_quant(qr.contiguous(), symmetric=True)[:2]
                    idx_pair = _custom_ops.scaled_int8_quant(qr.contiguous(), symmetric=True)[:2]
                if projections:
                    q = int8_mm(q_pair[0], weights[0], q_pair[1], scales[0], bf16)
                    idx = int8_mm(idx_pair[0], weights[1], idx_pair[1], scales[1], bf16)
                    q = q.view(rows, heads, dim)
                else:
                    q, idx = fixed_q, None
                q_out = insert(q, kv, cache, slots, pos, rope, heads, layer.eps, block,
                               False, mxfp8, True, False)
                return qr, kv, q_pair, q_out, idx

        os.environ[gate] = "0"
        ref_qr, ref_kv, ref_pair, ref_q, ref_idx = pipeline(packed.clone(), False, True)
        cache_ref = cache.clone()
        os.environ[gate] = "1"
        qr, kv, pair, q, idx = pipeline(packed.clone(), True, True)
        assert torch.isfinite(q).all() and torch.isfinite(idx).all()
        assert cache.count_nonzero().item() > 0
        qr_diff = (qr - ref_qr).abs().max().item()
        kv_diff = (kv - ref_kv).abs().max().item()
        code_diff = (pair[0].to(torch.int16) - ref_pair[0].to(torch.int16)).abs().max().item()
        scale_diff = ((pair[1] - ref_pair[1]).abs() / ref_pair[1]).max().item()
        q_rmse = (q.float() - ref_q.float()).square().mean().sqrt().item()
        q_relative_rmse = q_rmse / ref_q.float().square().mean().sqrt().item()
        changed_cache_bytes = (cache != cache_ref).count_nonzero().item()
        assert qr_diff <= 0.032 and kv_diff <= 0.032
        assert code_diff <= 2 and scale_diff <= 0.02 and q_relative_rmse < 0.025

        pool = [packed.clone() for _ in range(12)]
        times = {}
        for projections in (False, True):
            samples = {"stock": [], "fixed": []}
            for repeat in range(4):
                routes = (False, True) if repeat % 2 == 0 else (True, False)
                for fused in routes:
                    for buf in pool:
                        buf.copy_(packed)
                    os.environ[gate] = "1" if fused else "0"
                    pipeline(packed.clone(), fused, projections)
                    samples["fixed" if fused else "stock"].append(
                        elapsed(lambda value: pipeline(value, fused, projections), pool))
            ref_ms, fixed_ms = median(samples["stock"]), median(samples["fixed"])
            times["through_projections_and_insert" if projections else
                  "prepare_quant_and_insert"] = dict(
                      stock_ms=ref_ms, fixed_ms=fixed_ms, speedup=ref_ms / fixed_ms)
        print(json.dumps(dict(workload=workload, rows=rows, mxfp8=mxfp8,
                              contiguous_kv=kv.is_contiguous(), qr_max_diff=qr_diff,
                              kv_max_diff=kv_diff, int8_max_diff=code_diff,
                              scale_rel_diff=scale_diff, q_rel_rmse=q_relative_rmse,
                              changed_cache_bytes=changed_cache_bytes, **times)), flush=True)

if __name__ == "__main__":
    main()
