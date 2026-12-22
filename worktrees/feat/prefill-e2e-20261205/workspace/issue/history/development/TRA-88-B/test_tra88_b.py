#!/usr/bin/env python3
"""Exercise the real FlashMLA provider, PCP output and native inverse RoPE."""
import json
import os
from statistics import median
from types import SimpleNamespace

import torch
from flash_mla.flash_mla_interface import flash_mla_sparse_fwd
from hcu_adapter.kernels.mla_sparse_prefill_dtk import try_prefill
from hcu_vllm_das.v41_pcp_layer_split import HcuV41PcpAttention
from vllm.forward_context import override_forward_context

GATE = "HCU_MLA_PREFILL_ZERO_COPY"

class AttentionFixture(HcuV41PcpAttention):
    """Supply synthetic cache staging to the deployed forward_mqa method."""
    def _forward_prefill(self, q, positions, compressed_k_cache, swa_k_cache, output,
                         attn_metadata, swa_metadata, mxfp8_out=None):
        assert mxfp8_out is None and output._base is None  # Inference-mode slice.
        for start in range(0, q.shape[0], self.chunk_rows):
            end = min(start + self.chunk_rows, q.shape[0])
            assert try_prefill(
                q[start:end], swa_k_cache, self.indices[start:end], self.lengths[start:end],
                512**-0.5, 512, 448, 64, self.attn_sink, output[start:end],
                provider=flash_mla_sparse_fwd,
            )

    def _forward_decode(self, q, *, output, **kwargs):
        output.copy_(q)
        return 0

def milliseconds(call):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(12):
        call()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / 12

@torch.inference_mode()
def main():
    assert torch.cuda.device_count() == 1
    torch.manual_seed(42)
    rows, heads, dim = 4096, 64, 512
    dev, bf16 = "cuda", torch.bfloat16
    q = torch.randn((rows, heads, dim), dtype=bf16, device=dev)
    kv = torch.randn((2048, 1, dim), dtype=bf16, device=dev)
    positions = torch.arange(rows, device=dev)
    angles = positions[:, None].float() * torch.linspace(0.002, 0.2, 32, device=dev)
    layer = AttentionFixture.__new__(AttentionFixture)
    torch.nn.Module.__init__(layer)
    layer.compress_ratio = 0
    layer.compressed_cache_prefix = None
    layer.n_local_heads = heads
    layer.rope_head_dim = 64
    layer.rotary_emb = SimpleNamespace(cos_sin_cache=torch.cat((angles.cos(), angles.sin()), 1))
    layer.swa_cache_layer = SimpleNamespace(prefix="swa", kv_cache=kv)
    layer.indices = torch.randint(0, len(kv), (rows, 640), dtype=torch.int32, device=dev)
    layer.lengths = torch.full((rows,), 592, dtype=torch.int32, device=dev)
    layer.attn_sink = torch.zeros(heads, dtype=torch.float32, device=dev)

    meta = SimpleNamespace(num_decodes=0, num_decode_tokens=0,
                           num_prefill_tokens=rows, num_prefills=1)
    ctx = SimpleNamespace(attn_metadata={"swa": meta})

    def run(out):
        layer.forward_mqa(q, q[:, 0, :], positions, out)

    with override_forward_context(ctx):
        for chunk, tokens, decoded, expected in (
            (rows, rows, 0, True), (2048, rows, 0, False),
            (rows, rows-32, 0, False), (rows, rows, 32, False),
        ):
            layer.chunk_rows = chunk
            meta.num_prefill_tokens = tokens - decoded
            meta.num_decodes = int(decoded > 0)
            meta.num_decode_tokens = decoded
            ref, result = torch.empty_like(q), torch.empty_like(q)
            old_ptr = result.data_ptr()
            os.environ[GATE] = "0"
            run(ref)
            os.environ[GATE] = "1"
            run(result)
            torch.cuda.synchronize()
            assert (result.data_ptr() != old_ptr) is expected
            assert torch.equal(ref, result)
            print(json.dumps(dict(chunk_rows=chunk, actual_tokens=tokens,
                                  decode_tokens=decoded, swapped=expected,
                                  bit_exact_after_inverse_rope=True)), flush=True)
            del ref, result

        layer.chunk_rows = rows
        meta.num_prefill_tokens, meta.num_decodes, meta.num_decode_tokens = rows, 0, 0
        # Keep the caller's existing allocation live at the start of each sample.
        # Consecutive zero-copy calls replace it with the preceding result.
        out = torch.empty_like(q)
        samples = {"0": [], "1": []}
        for modes in (("0", "1"), ("1", "0"), ("0", "1"), ("1", "0")):
            for mode in modes:
                os.environ[GATE] = mode
                for _ in range(3):
                    run(out)
                samples[mode].append(milliseconds(lambda: run(out)))
        copy_ms, swap_ms = median(samples["0"]), median(samples["1"])
        print(json.dumps(dict(shape=list(q.shape), output_bytes=q.numel()*q.element_size(),
                              copy_ms=copy_ms, swap_ms=swap_ms,
                              speedup=copy_ms/swap_ms, saved_ms=copy_ms-swap_ms,
                              device=torch.cuda.get_device_properties(0).gcnArchName)),
              flush=True)

if __name__ == "__main__":
    main()
