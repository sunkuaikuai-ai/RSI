# TRA-109 · DSV4.1-Flash Decode INT8 scaled MM

The Adapter patch changes the existing Triton launch tiles for three gfx938 projections at M=24/30/36/42. The change reuses the installed scaled-MM custom op and its INT32 accumulation, FP32 row/channel scale multiplies, and BF16 writeback.

## Trace and shapes

The supplied TRA-108 aux dp0 trace (SHA-256 `f3b5c26f5bcd6af50003b30763cf8c38174d9d9b177b3e6666480a5edc00f562`) has five annotated M=30 target replays, each with 210 scaled-MM calls and 10.235–10.270 ms of summed kernel time. The whole gzip contains 1,404 calls and 72.596 ms across six target and six draft launches. The cited 586 calls and 21.15 ms could not be reproduced at either scope. Same-run aux ranks also show M=24. The earlier TRA-100 trace supplies the M=42 observation. M=36 is a configured FULL bucket.

Shapes come from the CT linear contracts and model layer definitions, attributed to kernels by graph correlation, stream, and neighboring quantization and consumer kernels. Each row below uses dp0 correlation `21663`, M=30, TP1.

| Projection | (N, K) | Calls | Kernel ms | TRA-109 |
| --- | --- | ---: | ---: | --- |
| `attn.fused_wqa_wkv` | (1792, 5120) | 40 | 1.500 | Retile |
| `attn.wq_b` | (32768, 1280) | 40 | 2.512 | |
| `attn.indexer.wq_b` | (4096, 1280) | 8 | 0.175 | |
| `attn.wo_b` | (5120, 8192) | 40 | 2.849 | Retile |
| `ffn.shared_experts.gate_up_proj` | (4608, 5120) | 40 | 1.860 | Retile |
| `ffn.shared_experts.down_proj` | (5120, 2304) | 40 | 0.927 | |
| `engram.wkv` | (25600, 6144) | 2 | 0.420 | |

The gfx938 vendor INT8 helper declines graph capture, so the installed Adapter dispatch calls the original Triton wrapper. The reviewed vLLM source (`647b570b130d2bc2694336dcd958cfe0d15d4288`, `compressed_tensors/triton_scaled_mm.py`) assigns a 64×64×256 tile to these three shapes. At M=30 that leaves 34 of 64 row positions outside the output and gives the narrow QKV grid just 28 CTAs for 64 CUs. TRA-109 uses 32×32×256 at M=24/30 and 64×32×256 at M=36/42. The three grids go from 28/80/72 CTAs to 56/160/144 in table order, with one row tile per column tile. The existing QKV merge and shared SwiGLU-to-INT8 handoff are already visible in the trace. Main and indexer `wq_b` share an input at only eight sites, and the run log reports that the existing reuse path failed its pinned ABI check.

**Estimated saving per target graph** is 0.62–1.24 ms of summed kernel time if the tuned calls improve by 10–20% on their 6.21 ms subtotal. This is a planning estimate from the trace and tile geometry. Device time and end-to-end TPOT savings require a GPU A/B, especially where these calls overlap the aux stream.

## Hot swap and validation

- The patch applies to `adapter-das` base `a625e68f65b3170516321d0a6d7059124a37c7a8`. The base bridge matches the source in the isolated TRA-108 service checkout byte for byte. `vllm-hcu` is at `91d593c23731f0e2b35e2fc055a3bfa9b5833cc5`.
- The live target is `hcu_adapter.bridges.vllm_scaled_mm`, with an existing `install.<locals>.dispatch` closure. The worker plan uses the running source hash and the patched full source, with `rebuild=["recapture"]` and `recapture={"modes":["FULL"]}`. The added helper and edited closure are installed in place. R1 enables the capture flag for both warmup and recording, so the existing Triton kernel sees the same tile in both phases. Undo restores the previous code and graph entries.
- Python compilation, forward `git apply --check` against the clean base, reverse application check, and all four `test_tra109.py` tests passed. The CPU tests cover dispatch and fallback, sampled exact INT8 dot and BF16 epilogue checks across 12 shape/bucket pairs, and the real RSIPod plan validation and commit/undo over 20 mocked FULL graph buckets. Validation ran locally on CPU. HCU graph capture, GPU numerical equivalence, and TPOT remain unmeasured.
