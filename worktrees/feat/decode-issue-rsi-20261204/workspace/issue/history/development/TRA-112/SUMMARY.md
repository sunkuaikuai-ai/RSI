# TRA-112 · Wave 2 native FlashMLA candidate

The candidate replaces the shared-memory weight handoff in the gfx938 H64/D512 MODEL1 combine with a wave-local register broadcast. It is opt-in through `FLASH_MLA_MODEL1_WAVE_COMBINE=1`. [Patch](flashmla-wave-combine.patch) · [Correctness and Graph probe](probe_wave2.py)

FlashMLA base is detached at `07ceff18e5a4c673b0162475f43e839c4db2ebbf`. Patch SHA-256 is `2f7d20b95478c75526a986725c01ebbef2d58bd22ae6d1be6772d7c65b6c624c`. The three changed files are in the lane checkout. The patch, probe and this summary are the handoff.

## What the 128K traces show

Both profiles use 131,072 input tokens and 1,024 generated tokens per request, 96 requests and concurrency 64. The matching benchmark records show 96 completed, zero failed, 12,582,912 input tokens and 98,304 output tokens. The archived `uniform_random` group comes from the supplied `comparison.json`. The later TRA-110 group uses each rank's listed target-graph correlation from `TRA-110-target-graph.json`. The TRA-110 transaction's RSIPod proof returned `zero_witness` for live Python calls and the transaction was undone. The archived GPU replay trace directly records `balanced_native_plan` launches. [Supplied comparison](../../../../ifb/d/rsipod_live/20261208_000649_KzhrDr/item24-verify/comparison.json) · [TRA-110 graph correlations](../../../../ifb/d/rsipod_live/20261208_082236_W4iWQE/item25-verify/TRA-110-target-graph.json) · [TRA-110 proof](../../../../ifb/d/rsipod_live/20261208_082236_W4iWQE/item25-verify/TRA-110/prove.json)

| Profile | Complete graphs over 8 ranks | Plan kernels per graph | Native producer + combine launches per graph | Producer duration sum, median per graph | Combine duration sum, median per graph | Median single combine |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| Supplied `uniform_random` | 48 | 40 `_fresh_native_plan` | 40 + 40 | 4.188 ms | 0.394 ms | 10.079 µs |
| Supplied `aux` | 48 | 40 `_fresh_native_plan` | 40 + 40 | 4.193 ms | 0.391 ms | 10.079 µs |
| TRA-110 balanced-plan replay | 40 | 38 `balanced_native_plan`, 2 `_fresh_native_plan` | 40 + 40 | 4.176 ms | 0.388 ms | 9.919 µs |

The producer name is `flash_fwd_splitkv_mla_fp8_sparse_kernel<KernelTemplate<(ModelType)1, 64, true>>`. `ModelType` 1 is MODEL1, and `true` selects dynamic main-bank lengths. The consumer name is `flash_fwd_mla_combine_kernel<cutlass::bfloat16_t, 512, 4, 64, 256, false>`. The `false` specialization reads split bounds from a prefix tensor. The 1,600 producer/consumer pairs in the TRA-110 groups are on the same stream, with a 0.001 µs median gap at profiler resolution. The combine range is 4.479–14.559 µs per launch. The 1,520 pairs immediately associated with `balanced_native_plan` have median producer and combine times of 108.638 µs and 9.919 µs. Rank 0 correlation `17463` gives a reproducible example with 40 pairs and a 63.823 ms graph span. [Rank 0 trace](../../../../ifb/d/rsipod_live/20261208_082236_W4iWQE/torch_profiler/dp0_pp0_tp0_dcp0_ep0_rank0.1796690756306431431.pt.trace.json.gz)

The producer accounts for most of the native pair's time. The trace exposes the combine as a repeated dependent stage after TRA-110, and source inspection identifies a block barrier across four independent waves. The selected change removes that barrier and software LDS traffic for weights while keeping the producer and merge arithmetic fixed. The observed 0.388 ms per graph is the entire combine duration sum and bounds the portion directly addressed in those graphs. Split FP32 scratch traffic, launch overhead, and scalar-broadcast cost still apply. Service TPOT needs its own paired measurement. Per-call selector widths, split counts, a verified extension hash and counters to rank producer load, math and writeback costs remain unavailable in the trace.

## Input and source boundary

| Native argument | DSV4.1 target |
| --- | --- |
| `q` | BF16 `[B,1,64,512]`, after Adapter pads heads. TRA-110 target graph descriptors report `B=24` in 35 groups and `B=30` in 5 groups. |
| Main bank and selectors | SWA cache `[pages,page,1,584]`, `uint8` in Adapter. `indices` is `int32[B,1,128]` on the TRA-110 balanced admission path. `topk_length` is `int32[B]`. |
| Extra bank and selectors | Compressed cache `[extra_pages,extra_page,1,584]`, `uint8`. `extra_indices` is `int32[B,1,K]` with serving K512 and supported K2048. `extra_topk_length` is `int32[B]`. SWA-only calls omit the extra bank. TRA-110's host dispatch admits both K values and the trace symbol does not distinguish them. |
| KV physical layout | All 576 B token payloads in a page precede the 8 B per-token scales. A payload is 448 OCP e4m3 NoPE bytes and 64 BF16 RoPE values. A scale row has seven e8m0 scale bytes and one padding byte. Main and extra page pitches are independent and 16 B aligned. |
| Sink, result and plan | `attn_sink` is FP32 `[64]` when present. BF16 output `[B,1,64,512]` and FP32 LSE `[B,64,1]`. On the 64-CU path the plan is int32 `[64,8]`, and its `num_splits` prefix is int32 `[B+1]`. |

- Adapter `hcu_adapter/kernels/mla_sparse_decode_dtk.py:150–183` selects and pads both banks and calls the native provider. The TRA-110 archived host plan gates balanced planning on `rows <= 64`, main width 128 and extra width 512 or 2048. Its Triton kernel redistributes full-tile rows and falls back to `_fresh_native_plan` for mixed tiles. [Adapter dispatch](../../../../../adapter-das/hcu_adapter/kernels/mla_sparse_decode_dtk.py#L150) · [Host plan](../../../../ifb/d/rsipod_live/20261208_082236_W4iWQE/item25-verify/TRA-110/plan.json) · [Balanced kernel](../../../../ifb/d/rsipod_live/20261208_082236_W4iWQE/item25-verify/TRA-110/_item25_tra110_mla_balanced_plan.py#L11)
- FlashMLA `csrc/api/sparse_decode.h:263–302` selects and checks MODEL1 584B. `:446–456` restricts the existing fixed-split path to D576 without the extra bank. `:597–649` reuses supplied metadata or generates it, and allocates FP32 partials in split mode. The new selection is at `:684–690`. [Sparse API](../_lanes/TRA-112/flashmla/csrc/api/sparse_decode.h#L263)
- The H64 MODEL1 instantiation launches `csrc/gfx93/decode/sparse_fp8/splitkv_mla.cuh:875–879,927–929`. `:118–164,269–295,705–711` handle packed reads, variable lengths and both banks. `:715–787` writes final output/LSE for an unsplit row and `:791–822` writes the existing FP32 partials for a split row. [H64 instantiation](../_lanes/TRA-112/flashmla/csrc/gfx93/decode/sparse_fp8/instantiations/model1_persistent_h64.cu#L5) · [Producer](../_lanes/TRA-112/flashmla/csrc/gfx93/decode/sparse_fp8/splitkv_mla.cuh#L791)
- `csrc/gfx9/decode/combine/combine.cu:59–67` derives the row's split count and bypasses combine work for a single split. Each wave owns one head. At `:150–167,185–192` the new specialization retains one FP32 weight in each lane and uses `v_readlane` to broadcast the current split's weight. The split loop is wave-uniform, and with at most 64 valid metadata parts each lane owns at most one weight. The stock path uses LDS and `__syncthreads()`. Both use the same max/sum reduction, sink factor, sequential FP32 accumulation, BF16 conversion and LSE convention. `:303–310` launches the new specialization with the same CTA geometry and zero dynamic LDS. [Combine](../_lanes/TRA-112/flashmla/csrc/gfx9/decode/combine/combine.cu#L150)

Admission requires gfx938, H64, `s_q=1`, MODEL1 584B, a main length tensor, 64 persistent parts, and the switch set to exactly `1`. D512/V512 and packed-cache checks already ran before selection. Native-generated and external plans share this contract. The stock launcher covers an unset or disabled switch, other architectures, other formats and shapes, and existing fixed split. `FLASH_MLA_SPARSE_DECODE_DISABLE_SPLITKV=1` continues to bypass the combine launch. One-split rows in a split-mode graph still return before the combine loads partials. Restore stock behavior by using `FLASH_MLA_MODEL1_WAVE_COMBINE=0` before capturing the stock graph.

## Build and probe on Wave 2

Run on the coordinator's Wave 2 host/container using the torch, DTK and gfx938 code object version intended for serving. Set `lane` to the TRA-112 `flashmla` checkout, `handoff` to this deliverable directory and `wave2_tmp` to an isolated scratch directory. Build inside a clean checkout, with the pinned CUTLASS submodule at `33e45645599f371c2382e67920085498f5905955`.

```bash
build="$wave2_tmp/flashmla-tra112"
git clone --no-checkout "$lane" "$build"
git -C "$build" checkout --detach 07ceff18e5a4c673b0162475f43e839c4db2ebbf
git -C "$build" submodule update --init --recursive csrc/cutlass/cutlass_3.2.1
git -C "$build" apply --check "$handoff/flashmla-wave-combine.patch"
git -C "$build" apply "$handoff/flashmla-wave-combine.patch"
(cd "$build" && FLASH_MLA_OPT=0 python3 setup.py build_ext --inplace)

python3 "$handoff/probe_wave2.py" --flashmla-root "$build" \
  --profile-dir "$wave2_tmp/native-plan-traces"
python3 "$handoff/probe_wave2.py" --flashmla-root "$build" \
  --adapter-root "$adapter_das" --balanced-plan "$tra110_balanced_py" \
  --profile-dir "$wave2_tmp/balanced-plan-traces"
```

Use the archived `_item25_tra110_mla_balanced_plan.py` for `tra110_balanced_py`, SHA-256 `7e680f242c86b07213fa3a81a535a4a6770ffe096ed37ff9ca3c5ac5659d48e9`. The second probe invokes the archived planner as an external metadata producer inside Graph capture and keeps the generated plan identical for stock and candidate merges. The unprofiled correctness loop compares output, LSE and split prefixes bitwise against switch-off eager for two length patterns on the same captured tensor addresses. The cases exercise K512 at B24/B30, K2048 at B1/B36, both page orders and pitches, SWA-only, mixed one/many splits, a 34-way split, empty rows, invalid slots and finite/±infinity sinks. H128, `s_q=2` and explicit no-split exercise stock branches. `--arch gfx936` uses the stock branches on a gfx936 device. `--profile-dir` verifies the actual replay kernel names, including candidate `...,false,true>` and the stock specialization elsewhere.

Archive the loaded `.so` SHA-256, build and device provenance, probe results, and replay profile evidence. Confirm zero workgroup LDS allocation and absence of `s_barrier` in the gfx938 candidate combine's disassembly. Compare the native pair by kernel duration on like-for-like K512 and K2048 shapes with the same partitioner. For serving, record a matched baseline and candidate using the coordinator's first-wave result to fix the Python planner. Confirm model accuracy before official no-profiler P95 TPOT, and archive a separate 128K graph trace that proves the new native symbol with the same producer and expected stock fallbacks. Use the existing serving workload and compare completed requests, failures and token totals.

## Offline verification

- `git diff --check` and `git apply --check --index` passed in a clean isolated clone at the exact base. Applying the patch reproduced all three lane files byte for byte. `git apply --reverse --check` passed there after application.
- Python syntax and `--help` passed. An extracted C++ dispatch gate passed 15 admission and fallback checks. PyTorch 2.12.1+cpu ran the probe's eight packed-cache fixture constructors, including quantize/dequantize shape and stride checks and both length patterns. A CPU scheduler model checked the mixed K512 counts and the K2048 34-way case. A CPU model of the weight exchange passed 189 cases with 2–64 splits, finite or masked partials, and sink scaling. These checks cover fixture and weight indexing. The Wave 2 probe checks device arithmetic.
- The local DTK 24.10 compiler lowered a standalone HIP broadcast using the same intrinsic sequence to `v_readlane_b32`, with zero group-segment bytes on its gfx936 target. It rejected `gfx938` as an invalid target ID. Host PyTorch is CPU-only and the FlashMLA CUTLASS submodule is uninitialized in the lane. The patched gfx938 `.so` build, disassembly, Graph execution, model accuracy and performance remain pending Wave 2.
