# TRA-88-B | Zero-copy FlashMLA prefill output

STATUS: FROZEN_GPU_VERIFIED

The two patches apply independently of TRA-88-A to `vllm-hcu@683bbfe` and `adapter-das@9fcefce`. Layer-split attention authorizes the adapter to pass its original BF16 output tensor into AMD `forward_mqa` for full, decode-free prefill. For a single FlashMLA call that covers the entire buffer, the adapter rebinds the root's storage to the provider result. AMD inverse RoPE then reads that root. This also works for inference-mode slices, where PyTorch does not track `_base`. Partial chunks, padding and mixed decode keep their original copy path. `HCU_MLA_PREFILL_ZERO_COPY=0` disables the dispatch.

TRA-75's `prefill_workspace.py` keeps its prepared-KV, sparse-dequant and selector reuse routing. Those paths change gather/selector handling, and they still pass the per-chunk output view to the same FlashMLA ABI. The adapter admits a swap only when the final chunk argument matches the full root's extent, strides and address. The patches touch neither FP4 indexer RoPE nor QKV-A.

The nmz16 GPU 0 fixture used the real installed FlashMLA provider, the patched PCP output seam, and deployed AMD `forward_mqa` and inverse RoPE. The fixture supplies synthetic cache/selectors at the prefill boundary. All four cases matched stock bitwise after inverse RoPE.

| Case | Output behavior |
| --- | --- |
| 4096 rows, one call | Swapped the root's storage |
| 4096 rows, two 2048-row calls | Copied each chunk |
| 4064 valid rows in a 4096-row buffer | Copied valid rows and preserved the zero tail |
| 32 decode rows in a 4096-row buffer | Copied the prefill output and preserved the decode result |

A `[4096,64,512]` BF16 output is 268,435,456 bytes. The fixture measured 3.887 → 3.585 ms through FlashMLA and inverse RoPE, saving 0.303 ms per call. Across the 80 calls in the archived nmz10 trace, that is an estimated 24.2 ms of saved time. [GPU log](nmz16.log) · [Test](test_tra88_b.py)

Both patches passed `git apply --check` against their designated main checkouts. TRA-84 applied after TRA-88-B on the vLLM-HCU detached worktree. [vLLM-HCU patch](vllm-hcu.patch) · [Adapter patch](adapter-das.patch)
