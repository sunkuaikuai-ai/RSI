# TRA-113 LightOp FP4 Decode scorer

**Offline candidate for Wave 2.** [lightop.patch](lightop.patch) changes one load block in the existing `lightop.op` scorer. It applies to LightOp `c43e7fc76f18a756079a44505bd21cf950075860`. The native ABI and the Adapter dispatch stay the same. Patch SHA-256 is `8778af149aec818e44ced4b303a96b814c669d172247d144d0240e8158ac8c29`.

## Target graph

The latest full-expert aux profile has 48 complete target graphs across eight BW1100 ranks (gfx938, 64 CUs, wave64). I matched each manifest start time to the first GPU event of its HIP Graph correlation. The manifest identifies the target by 40 DeepEP dispatch/combine quartets and excludes the draft graphs. Observed row buckets were 24 (24 graphs) and 30 (16 graphs), with eight graphs whose host annotation did not resolve the row count. The aux median target-graph span is 61.2359 ms. [Comparison manifest](../../../../ifb/d/rsipod_live/20261208_000649_KzhrDr/item24-verify/comparison.json)

| Stage | Aux launches per target graph | Aux median sum per graph | Full-expert uniform-random median |
| --- | ---: | ---: | ---: |
| LightOp `fp4_paged_logits_row_reuse<32, false>` | 8 | **2.6935 ms** | **2.6872 ms** |
| `adaptive_topk_kernel<512, false, false, false, false>` | 8 | 0.7042 ms | 0.7021 ms |
| Triton `_topk_live_scores` / `_topk_native_output` | 8 each | 0.2037 / 0.0982 ms | 0.1990 / 0.0978 ms |
| Triton `_stage_fp4_live_pages` | 3 | 0.1302 ms | 0.1300 ms |
| LightOp `fp4_paged_logits_metadata` | 8 | 0.0570 ms | 0.0572 ms |
| Core Triton `_indexer_k_norm_rope_quant_store_kernel` | 4 | 0.0298 ms | 0.0299 ms |

Aux rank 0, trace ID `B7D409726C78430386DB2E03999401CB`, correlation `21663`, is a 30-row graph spanning 61.2761 ms. All eight scorer launches ran on stream 101 immediately after their planner. The first three followed the staging kernel and took 265.4–267.2 µs each. The other five took 494.4–496.5 µs each. Their sum was 3.2762 ms. That split is consistent with the ratio-2 staged and ratio-1 direct cache paths. The trace does not contain per-call tensor shapes, lengths or stall counters. Duration sums identify the scorer as the dominant FP4 Indexer stage and do not estimate the patch's latency or TPOT gain. TRA-104 owns the adjacent Top512 selection candidate. TRA-109 scaled_mm, TRA-112 FlashMLA, TRA-114 mHC and W4A8 MegaMoE are separate. [Aux rank-0 trace](../../../../ifb/d/rsipod_live/20261208_000649_KzhrDr/item24-verify/isolated-tra108/workspace/ifb/d/rsipod_live/20261208_003148_S5J3EM/torch_profiler/dp0_pp0_tp0_dcp0_ep0_rank0.1796662429884259507.pt.trace.json.gz)

## Serving path and shapes

1. The aux service logs Core vLLM 0.33.0, DSpark(5), MXFP4 Lightning Indexer cache and `use_flattening=True supports_varlen=False (next_n=6, use_fp4_cache=True)`. The Decode launcher sets TP1, DP8, EP, block size 64 and max model length 262144. `ifb/runtime.sh:69,194–206` uses source overlays for the plugin and Adapter and requires Core from container site-packages. [Aux log](../../../../ifb/d/rsipod_live/20261208_000649_KzhrDr/item24-verify/isolated-tra108/workspace/ifb/d/rsipod_live/20261208_003148_S5J3EM/vllm_server.log#L768) · [Launcher](../../../../ifb/d/serve_d.sh#L123) · [Runtime](../../../../ifb/runtime.sh#L193)
2. Core reference `5afd48292984d91cf35057e231e4986bd792a284`, `vllm/models/deepseek_v41/attention.py:1034–1054,1371–1407,1428–1469`, calls `self.indexer.indexer_op` from the attention body and constructs `SparseAttnIndexer` with `use_fp4_cache` in the dense-logits configuration. `vllm/v1/attention/backends/mla/indexer.py:1725–1766` divides live lengths by compress ratio and publishes flattened row metadata. All four Core constructor digests at that reference revision match the plugin's admission anchors. The archived log gives the Core version and source line anchors, with the container wheel's exact Git SHA still to be recorded. [Core reference](</public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/vllm/vllm/models/deepseek_v41/attention.py:1034>) · [Plugin anchors](../../../../../vllm-hcu/adapter_extension/src/hcu_vllm_das/fp4_indexer.py#L25)
3. Adapter `a625e68f65b3170516321d0a6d7059124a37c7a8`, `hcu_adapter/features/dsv41/fp4_indexer.py:27–67,91–181`, admits MXFP4 and dense logits with optional candidate masking. Plugin `91d593c23731f0e2b35e2fc055a3bfa9b5833cc5`, `v41_indexer_activation.py:301–336`, registers the OOT `HcuV41SparseAttnIndexer`. The Adapter's `v41_fp8_indexer.py:631–640` dispatches `_hcu_fp4` to the plugin's `_fp4_execute` at `v41_indexer.py:169–172`. The observed aux snapshot had its recorded TRA-108 overlap changes. The scorer bridge and FP4 dispatch sources match the stated revisions. [Adapter dispatch](../../../../../adapter-das/hcu_adapter/features/dsv41/v41_fp8_indexer.py#L631) · [Plugin dispatch](../../../../../vllm-hcu/adapter_extension/src/hcu_vllm_das/v41_indexer.py#L169) · [Aux provenance](../../../../ifb/d/rsipod_live/20261208_000649_KzhrDr/item24-verify/candidate-provenance.txt)
4. Plugin `fp4_indexer_lightop.py:48–110,530–566` verifies the Python signatures and native symbol identities, stages non-64-record pages, computes GPU schedule metadata, and calls `lightop.attention.mqa.paged_mqa_logits_fp4`. The wheel wrapper forwards to `lightop.op.paged_mqa_logits_fp4` via `python/lightop/attention/mqa.py:162–200` and the pybind export at `csrc/pybind/export.cpp:1824–1837`. `setup.py:602–632` compiles that source into `lightop/op*.so`. The trace proves the native scorer and planner ran. The archived files do not contain the loaded LightOp path, wheel version or binary digest, so `c43e7fc7` identifies the patch base. [Provider](../../../../../vllm-hcu/adapter_extension/src/hcu_vllm_das/fp4_indexer_lightop.py#L530) · [Wrapper](../_lanes/TRA-113/lightop/python/lightop/attention/mqa.py#L162) · [Binding](../_lanes/TRA-113/lightop/csrc/pybind/export.cpp#L1824)

At the wheel boundary, for flattened Decode rows `M`, Q is uint8 `[M,1,32,64]` (packed E2M1, D=128), Q scales are int32 `[M,1,32]` (four UE8M0 bytes per word), and weights are FP32 `[M,32]`. The scorer consumes int32 lengths `[M]`, int32 block table `[M,blocks]` with width sufficient for the live prefix, and uint8 cache `[P,64,1,68]` with 4096 payload bytes then 256 scale bytes per page. Ratio 1 can use allocator pages directly. Ratio 2 uses 32-record source pages staged into the 64-record layout. FP32 output is `[M,262144]` at ratio 1 and `[M,131072]` at ratio 2, with only the live prefix written. The 131072-token benchmark input implies approximately 131K and 65K live positions before Decode growth. Uniform verified DSpark rows pass six rows per request, so M=24/30 means four/five requests and falls below the eight-request paired-schedule threshold. Ragged or remapped metadata can pass one row per request and still reach the same `<32, false>` specialization. [Row grouping](../../../../../vllm-hcu/adapter_extension/src/hcu_vllm_das/fp4_rowgroup.py#L6) · [Native ABI](../_lanes/TRA-113/lightop/csrc/mqa_logits/paged/paged_mqa_logits_fp4.h#L21)

## Change and fallback

`csrc/mqa_logits/paged/paged_mqa_logits_fp4.cu:513–573` is the sole edit. On gfx938 with the shared BF16-Q cache, H=32 and 64-record pages, a wave begins at `split * 256 + wave * 64`. If at least 64 positions remain, all four tiles belong to one fully visible page. The added branch computes its physical base once and reads the same scale words and aligned 16-byte payload fragments at fixed offsets. It replaces the four per-tile address and per-lane predicate sequences for a full page. The existing scoring, scale eligibility, BF16 fallback, row pairing, masks, output stores and schedule remain in use.

The host selects this cached kernel for scheduled dense H32 on gfx938/64-CU with a long output width (`paged_mqa_logits_fp4.cu:1044–1068` after patch). The same load optimization applies whether the kernel handles paired or individual schedule routes. A partial page uses the original masked loads and pad values. H16/H64, sparse block-8, noncached/grid scheduling, gfx938/72-CU, gfx936 and other architectures retain their existing load paths. FP8, prefill and sparse candidate scoring use other calls. Missing planner support keeps the existing fully staged Decode path. A missing or incompatible native scorer fails the plugin preflight. The existing supported rollback for this candidate is to load the baseline LightOp artifact in a fresh process. [Candidate source](../_lanes/TRA-113/lightop/csrc/mqa_logits/paged/paged_mqa_logits_fp4.cu#L513) · [Native launch](../_lanes/TRA-113/lightop/csrc/mqa_logits/paged/paged_mqa_logits_fp4.cu#L1044)

## Offline checks

- `git diff --check` passed. An isolated index populated from the exact baseline via `git archive` passed `git apply --check --index`. Applying the patch there produced the same source bytes as the lane.
- Python 3.11 syntax and the CPU fixture/reference check passed for all 10 cases with two input sets each using PyTorch 2.12.1+cpu. A Clang C++17 host harness extracted the baseline and candidate load code. It matched payload and scale bytes in 133,120 comparisons with the gfx938 branch enabled and another 133,120 with it disabled, covering all lanes, 1–65 visible positions, both tested page strides and dense/sparse fallback shapes.
- The extracted load code compiled to AMDGPU assembly on a gfx936 proxy with the branch forced on. The fast branch emitted indexed loads at fixed payload offsets 0/1024/2048/3072 and scale offsets 0/64/128/192. Proxy VGPR count increased from 25 to 27 for the combined fast/tail test body. The local DTK 25.04-rc4 compiler rejects gfx938, so the full gfx938 translation unit, resource usage and wheel build remain unverified.

## Wave 2 build and evidence

In the coordinator's matching HCU build container, use two isolated source copies at `c43e7fc7` and apply `lightop.patch` to the candidate copy. Use the container's Python, HIP PyTorch, DTK with gfx938 support, AICC and wheel build dependencies. Build each copy from its root with a separate output directory.

```bash
ROCM_HOME=/opt/dtk PYTORCH_ROCM_ARCH=gfx938 MAX_JOBS=8 \
  python3 setup.py bdist_wheel --dist-dir "$wave2_wheel_dir"
```

Record build logs, source/patch identity, wheel SHA-256 and the extracted `lightop/op*.so` SHA-256 for each arm. The generated version derives its Git identity from HEAD, so both arms can report the same commit. Component probes can import the unpacked wheels from separate directories without a wheel install. Run the commands on the same coordinator-selected gfx938/64-CU device with the same Torch/DTK.

```bash
PYTHONPATH="$base_pkg${PYTHONPATH:+:$PYTHONPATH}" python3 "$probe" \
  --expect-sha256 "$base_so_sha" --output base-fp4.json
PYTHONPATH="$candidate_pkg${PYTHONPATH:+:$PYTHONPATH}" python3 "$probe" \
  --expect-sha256 "$candidate_so_sha" --output candidate-fp4.json
python3 "$probe" --compare base-fp4.json candidate-fp4.json
```

Set `probe` to [probe_fp4_wave2.py](probe_fp4_wave2.py) and `base_pkg`/`candidate_pkg` to directories containing the respective unpacked packages. The probe uses the wheel planner and scorer with `out=None`, checks sampled dequantized FP64 results, exact eager/Graph parity, sentinel tails and complete live-logit identity across wheels. It replays after changing Q, scales, K, weights, lengths and block table at the same addresses. It includes M24/M30 at both live-length scales, non-grouped and paired schedules, a padded page stride, H16, short persistent, dense-grid and sparse-grid cases.

For admission, retain device probe JSON, matched scorer timings at M24/M30 and both live-length scales, and a separate all-rank serving trace showing the same FULL target graph route with the candidate binary loaded. Rank provenance must identify the loaded `lightop.op` path and SHA-256 and the Core/Adapter/plugin stack. Confirm native gfx938 resource usage and compare scorer timings with the same masks and live lengths. Use the coordinator's same-round model accuracy and profiler-off P95 TPOT checks after the first wave. The historical trace establishes reachability and priority. Candidate kernel timing, Graph replay and model behavior remain pending device validation.
