# TRA-109-v2 · DSV4.1-Flash Decode INT8 GEMM

The Adapter patch supersedes TRA-109 v1 on `a625e68f65b3170516321d0a6d7059124a37c7a8`. It covers all seven channel-INT8 `scaled_mm` shapes in the post-v1 target graph and the separate grouped `wo_a` projection at M=6/12/18/24/30/36/42/48. The model uses one fused Q/KV-A projection and two distinct output projections, grouped `wo_a` and dense `wo_b`. The v1 tiles for its three projections at M=24/30/36/42 are preserved. [Adapter patch](adapter-das.patch)

## Post-v1 trace

The TRA-109 transaction's trace manifest identifies the eight post-v1 rank files in `20261208_082236_W4iWQE/torch_profiler`. Matching HIP graph correlations to the target annotations gives 40 complete target replays with 40 routed-expert layers and 210 `scaled_mm` launches each. There are 28 pure M=24 replays, 11 pure M=30 replays and one with 24 generation rows plus six context rows. It also gives 40 unannotated draft launches with 24 `scaled_mm` calls each. Another target/draft pair per rank has GPU events but its host graph launches are outside the profiler window. Those boundary pairs are excluded from the medians. Shapes come from the model and quantization contracts and neighboring producer/consumer kernels on the same stream. The trace lacks tensor shapes and launch grids. [Post-v1 trace manifest](../../../../ifb/d/rsipod_live/20261208_082236_W4iWQE/item25-verify/TRA-109/trace-files.json) · [Target graph correlations](../../../../ifb/d/rsipod_live/20261208_082236_W4iWQE/item25-verify/TRA-109-target-graph.json)

Pure-decode target medians drop from 10.219 to 8.501 ms of `scaled_mm` at M=24 and from 10.228 to 8.516 ms at M=30, about 1.71 ms per graph. The supplied TRA-108 aux rank-0 M=30 graph (correlation 21663) independently sums to 10.242 ms over 210 calls. The 21.15 ms bucket did not match a single target replay. End-to-end v1 graph median fell from 63.999 to 62.107 ms and modeled MBU rose from 42.93% to 44.24%. In the recorded separate unprofiled 96/96 request batches, mean/P95 TPOT went from 17.315/18.643 to 17.646/19.043 ms/token and P95 ITL went from 87.900 to 93.963 ms. [TRA-108 aux rank 0](../../../../ifb/d/rsipod_live/20261208_000649_KzhrDr/item24-verify/isolated-tra108/workspace/ifb/d/rsipod_live/20261208_003148_S5J3EM/torch_profiler/dp0_pp0_tp0_dcp0_ep0_rank0.1796662429884259507.pt.trace.json.gz) · [v1 comparison](../../../../ifb/d/rsipod_live/20261208_082236_W4iWQE/item25-verify/comparison.json)

### Target replay inventory

Times are medians of summed kernel duration per complete replay. Each row uses the model's per-rank TP1 shape. `BM` is 16 at M=6/12, 32 at M=18/24/30 and 64 at M=36/42/48. Tile dimensions are M×N×K.

| Operation | Shape (N, K) | Calls | Post-v1 ms, M=24 | Post-v1 ms, M=30 | v2 policy |
| --- | --- | ---: | ---: | ---: | --- |
| `attn.fused_wqa_wkv` | (1792, 5120) | 40 | 1.008 | 1.009 | BM×32×256, keeps v1 where already tuned |
| `attn.wq_b` | (32768, 1280) | 40 | 2.510 | 2.505 | BM×64×256 at M≤30, 64×64×128 at M≥36 |
| `attn.indexer.wq_b` | (4096, 1280) | 8 | 0.169 | 0.174 | BM×32×256 |
| `attn.wo_b` | (5120, 8192) | 40 | 2.016 | 2.023 | BM×32×256, keeps v1 where already tuned |
| `ffn.shared_experts.gate_up_proj` | (4608, 5120) | 40 | 1.383 | 1.390 | BM×32×256, keeps v1 where already tuned |
| `ffn.shared_experts.down_proj` | (5120, 2304) | 40 | 0.991 | 0.991 | BM×32×256 |
| `engram.wkv` | (25600, 6144) | 2 | 0.418 | 0.415 | BM×64×256 at M≤30, 64×64×128 at M≥36 |
| **All target `scaled_mm`** | | **210** | **8.501** | **8.516** | **All seven shapes** |
| `attn.wo_a` (`_grouped_int8`) | 8 × (1024, 4096) | 40 | 1.312 | 1.311 | Per-group BM×32×256 with the same quantized input and scale layout |
| Routed-expert `ffn.gate` (native BF16→FP32) | (384, 5120) | 40 | 3.418 | 3.411 | Native. A different BF16 reduction order can change expert selection. The existing bitwise stagger tests omit M=24/30. |
| Compressor `fused_wkv_wgate` (native BF16→FP32) | (1024, 5120) | 4 | 0.379 | 0.378 | Native BF16 custom path |
| `attn.indexer.weights_proj` (native BF16) | (32, 5120) | 8 | 0.072 | 0.072 | Native BF16 linear |
| `attn.indexer.wk` (native BF16, compressor latent input) | (128, 512) | 4 | 0.040 | 0.040 | Native BF16 linear |
| mHC pre GEMM + sum of squares | Fused mHC contraction | 3 | 0.073 | 0.072 | Fused mHC path |
| FP4 paged indexer logits | 32 heads × 128, variable cache lengths | 8 | 2.689 | 3.272 | Paged logit kernel |
| Native W4A8 routed gate/up and down GEMMs | (4608, 5120), (5120, 2304), per expert | 40 + 40 | 18.833 | 18.972 | Existing masked-expert kernels |

The four newly tiled target `scaled_mm` shapes account for about 4.08 ms per graph after v1. A 10–20% saving there plus 5–15% on the 1.31 ms grouped projection implies **0.47–1.01 ms less summed kernel time per target graph**. These percentages are planning assumptions. Narrowing columns increases the grid for indexer Q and shared down. For main WQ-B, the M≤32 baseline uses N tiles of 128, so the candidate doubles the CTA count while shrinking the row tile. For wide outputs at M≥36, the smaller K tile reduces the operand footprint and doubles the K-loop iterations. The grouped projection doubles the grid from 128 to 256 CTAs and leaves group, quantizer, accumulation and scale order intact. The edits keep each output element in one CTA with INT32 accumulation and one FP32 scale epilogue. Launches can overlap other streams. GPU timing, graph critical-path benefit and end-to-end TPOT for v2 remain open.

### Draft replay inventory

Kernel order gives three context QKV calls, five scaled-MM calls per draft layer across three layers, and six vocabulary calls. The vocabulary dimensions match the pinned adapter's TP1 vocabulary-head contracts. Draft row counts are unavailable in these trace annotations. The shape policy can apply when those calls are captured at an admitted M. The target FULL receipt alone does not establish that the independent DSpark replay bank refreshed, and the estimate above gives it zero credit. [DSpark and vocabulary contract](../_lanes/TRA-109-v2/vllm-hcu/tests/vllm033/gfx938/test_v41_int8_projections.py)

| Draft operation | Shape (N, K) | Calls | Post-v1 ms per replay | v2 policy |
| --- | --- | ---: | ---: | --- |
| Context KV precompute via fused QKV-A | (1792, 5120) | 3 | 0.106 | Same fused QKV-A tile as target |
| Draft fused QKV-A | (1792, 5120) | 3 | 0.103 | Same fused QKV-A tile as target |
| Draft WQ-B | (32768, 1280) | 3 | 0.178 | Same WQ-B tile as target |
| Draft WO-B | (5120, 8192) | 3 | 0.207 | Same WO-B tile as target |
| Shared gate/up | (4608, 5120) | 3 | 0.137 | Same shared gate/up tile as target |
| Shared down | (5120, 2304) | 3 | 0.069 | Same shared down tile as target |
| Draft vocabulary head | (129280, 5120) | 1 | 0.672 | BM×128×256 at admitted M during capture |
| Draft Markov W2 | (129280, 256) | 5 | 0.375 | BM×128×256 at admitted M during capture |
| Draft grouped WO-A | 8 × (1024, 4096) | 3 | 0.096 | Same grouped WO-A tile as target |
| Draft projection before context KV (BF16, inferred `main_proj`) | (5120, 5120 × target layer count) | 1 | 0.129 | Native BF16 linear |
| Draft router (native BF16→FP32 and split reduction) | (128, 5120) | 3 + 3 | 0.063 | Native BF16 router |
| Draft mHC pre GEMM + sum of squares | Fused mHC contraction | 1 | 0.023 | Fused mHC path |
| Draft native routed expert gate/up and down | (4608, 5120), (5120, 2304), per expert | 3 + 3 | 0.512 | Existing masked-expert kernels |

## RSIPod full recapture and undo

The worker plan updates `hcu_adapter.bridges.vllm_scaled_mm` and `hcu_adapter.kernels.dsv41_grouped_int8_triton` in place. Both module paths are used by the reference service. The bridge keeps the existing registered custom-op dispatch and R1 enables the capture flag for warmup and recording. The grouped launcher looks up the already-present vLLM monitor so standalone callers do not acquire a vLLM import dependency. The patch needs only the two Adapter source files. The isolated `vllm-hcu` remains at `91d593c23731f0e2b35e2fc055a3bfa9b5833cc5`.

1. Generate a worker plan from this directory using the patched lane sources. Use `--plan base` if the service is at the pinned Adapter base. Use `--plan v1` if the running transaction uses the recorded v1 source. Each plan pins the corresponding source hashes. The base plan explicitly targets the registered dispatch and adds its helper. The v1 plan replaces the existing helper and uses the same dispatch. Both target the existing grouped launcher.

   ```bash
   python3.11 test_tra109_v2.py --plan base --id tra109-v2-001 > plan.json
   ```

2. Use the active service's private RSIPod control directory and its `adapter.client` Python environment. The frontend drains generation for the transaction and resumes when the code hashes and recapture receipt agree. Submit the plan once and retain its receipts.

   ```bash
   python3 - <<'PY'
   import json
   import os
   from pathlib import Path
   from adapter.client import send

   root = os.environ["RSIPOD_KERNEL_DIR"]
   plan = json.loads(Path("plan.json").read_text())
   result = send(root, {"op": "txn", "plan": plan}, timeout=360)
   print(json.dumps(result, indent=2))
   assert result.get("outcome") == "committed" and result.get("held") is False
   receipt = result["receipt"]
   assert receipt["commit_hashes"]["agree"] is True
   rebuilt = receipt["rebuild"]
   assert rebuilt["ok"] and set(rebuilt["ranks"]) == {str(r) for r in range(8)}
   required = {("FULL", m) for m in plan["recapture"]["sizes"]}
   for rank in rebuilt["ranks"].values():
       assert rank["ok"] and required <= {tuple(entry[:2]) for entry in rank["captured"]}
   PY
   ```

3. Inspect the generated kernel launches in a new target replay and the DP8 receipt. The earlier automatic v1 plan included the dormant installer and reported `zero_witness` on it. The v2 plan targets dispatch or its helper directly. FULL replay can bypass Python, so capture evidence and a GPU profile are the execution checks. Undo with `{"op":"undo","txn":"tra109-v2-001"}` through the same channel. Undo restores the predecessor's Python functions and original graph entries. When starting from v1, undo v2 first to get back to v1. The `at_base` operation applies after the stack is unwound to the service base. [v1 R1 receipt](../../../../ifb/d/rsipod_live/20261208_082236_W4iWQE/item25-verify/TRA-109/commit.json)

## Local verification

- `py_compile` passed for both modified modules and the test script. Forward `git apply --check` passed on clean `a625e68` source and the applied files match the isolated working copy. Reverse application check and `git diff --check` passed.
- All seven CPU tests passed. They cover the 72 dense dispatch pairs, eight grouped launches, sampled INT32 dot and BF16 epilogue comparisons, fallback contracts, all 20 mocked FULL buckets, the base and real v1-plan upgrade paths, undo, and a forced recapture failure. The harness uses RSIPod's real Host/Side/R1 transaction code and mocked CUDA launches on one worker. HCU compilation, real capture, and GPU numerical and latency results for v2 remain unverified. [Test script](test_tra109_v2.py)
