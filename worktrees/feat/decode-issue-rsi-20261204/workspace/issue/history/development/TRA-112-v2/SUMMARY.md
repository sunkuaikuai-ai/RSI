# TRA-112-v2 · Decode FlashMLA producer

The patch adds an opt-in gfx938 producer for MODEL1 584-byte KV, BF16 Q `[B,1,64,512]`, SWA K128 and extra K512 at `B=24..30`. It keeps one request's Q tile in LDS and reads a single fragment for each QK MMA. It also packs adjacent FP32 split-output writes into 64-bit stores. The matched offline gfx938 compile eliminated all 40 VGPR spills and 164 bytes of scratch per lane. This is a Wave-2 FlashMLA `.so` candidate. Launch with `FLASH_MLA_MODEL1_LDS_Q=1` before capture. [Patch](flashmla-producer.patch) · [CPU tests and standalone GPU probe](test_tra112_v2.py)

## Baseline attribution

Rank 0 correlation `21663` in the supplied trace contains 40 MODEL1 H64 dynamic-length producers totaling **4.963477 ms**, or **124.087 µs/call**. The two short launches take 32.959 and 33.759 µs. The 38 long launches average **128.862 µs**. The symbol and `_fresh_native_plan` identify the producer and its planner. The trace omits call arguments, so it cannot certify selector width or patch admission for each launch. The B24/B30 flattened shapes and K512 scope come from the serving contract. [Supplied rank-0 trace](../../../../ifb/d/rsipod_live/20261208_000649_KzhrDr/item24-verify/isolated-tra108/workspace/ifb/d/rsipod_live/20261208_003148_S5J3EM/torch_profiler/dp0_pp0_tp0_dcp0_ep0_rank0.1796662429884259507.pt.trace.json.gz) · [Adapter dispatch](../_lanes/TRA-112-v2/adapter-das/hcu_adapter/kernels/mla_sparse_decode_dtk.py#L150)

The 40 `sbtopk::gatherTopK` calls total **3.226999 ms**, and their 40 bitonic sorts total **0.480439 ms**. All six complete graphs repeat the same stream-local sequence in all 40 layers. FP32 uniform sampling precedes the gather and sort. Float and int fills and DeepEP dispatch follow. `DistributionBasedRouting._sample_expert_ids` in the vLLM 0.33 container uses `torch.rand(num_tokens, num_experts)` and sorted `torch.topk(scores, top_k)` for `uniform_random`. This is routing simulation. The attention stream shows eight `_topk_live_scores → adaptive_topk_kernel → _topk_native_output` sequences and one separate `mbtopk::gatherTopK` in each complete graph. The 3.707438 ms figure therefore measures the repeated routing simulator group on its own stream. Duration sums across the routing and attention streams do not establish a combined graph critical path. [Run comparison and routing mode](../../../../ifb/d/rsipod_live/20261208_000649_KzhrDr/item24-verify/comparison.json)

## Producer diagnosis and change

In the stock 256-thread workgroup, 16 heads share each 64-selector tile. Four head workgroups repeat the same irregular gather of 448 FP8 NoPE bytes, 64 BF16 RoPE values and eight scale bytes per token. The producer expands seven E8M0-scaled NoPE slices to BF16, uses the BF16 K fragments for QK, then stages transposed V fragments through LDS for PV. It holds the full register Q fragment across both banks, while packed KV, transposed V, the FP32 output accumulator and the scheduler/writeback state also need registers. The matched gfx938 code object emits a 40-dword private-memory store and reload sequence around its main loops. Those VMEM operations, the repeated dependent gather/dequant work and the LDS handoffs explain why a payload-only effective MBU of 5.0–5.6% can coexist with a long launch. The trace supplies elapsed time, while the compiler and disassembly show the pressure mechanism. HBM/cache counters and a time breakdown by instruction class are unavailable. [Producer source](../_lanes/TRA-112-v2/flashmla/csrc/gfx93/decode/sparse_fp8/splitkv_mla.cuh#L319)

The candidate moves Q past the existing 32 KiB shared-memory region into its own 16 KiB segment. Four stock Q DMA instructions populate two `[8 K slices,64 lanes,8 BF16 values]` planes. One wait and workgroup barrier make Q visible. Each QK operation then reads two 16-byte LDS fragments with the same lane/element mapping and MMA order as stock. The partitioner, live lengths, invalid-ID handling, RoPE/NoPE accumulation and softmax order stay the same. The FP32 split store covers the same adjacent columns from `acc_o` with a `float2` store. D512 contiguous scratch makes each pair 8-byte aligned. Both paths use the same native metadata and split-output buffers. [Q staging](../_lanes/TRA-112-v2/flashmla/csrc/gfx93/decode/sparse_fp8/splitkv_mla.cuh#L378) · [Q fragment](../_lanes/TRA-112-v2/flashmla/csrc/gfx93/decode/sparse_fp8/splitkv_mla.cuh#L542) · [FP32 store](../_lanes/TRA-112-v2/flashmla/csrc/gfx93/decode/sparse_fp8/splitkv_mla.cuh#L849)

| Offline gfx938 evidence | Stock | Candidate |
| --- | ---: | ---: |
| Allocated VGPRs | 256 | 233 |
| Spilled VGPRs | 40 | 0 |
| Scratch bytes/lane | 164 | 0 |
| Static instructions reported by AICC | 2,643 | 2,464 |
| Private `buffer_store_dword` / `buffer_load_dword` sites | 40 / 40 | 0 / 0 |
| `s_barrier` sites | 24 | 20 |
| Split-output store sites | 32 × 32-bit | 16 × 64-bit |
| Dynamic LDS requested at launch | 32 KiB | 48 KiB |

The 48 KiB request limits the candidate to one resident CTA per CU on the trace device's 64 KiB LDS pool. Stock can fit two by LDS size. Earlier gfx936/gfx928 compile remarks in the archived multi-arch log show 42 spills. The matched gfx938 evidence above uses the same AICC, flags and CUTLASS for both arms. Both stock persistent H64 specializations retain identical gfx938 machine instructions. [Stock compiler report](../_lanes/TRA-112-v2/flashmla/build/tra112-v2/base.log) · [Candidate multi-arch report](../_lanes/TRA-112-v2/flashmla/build/tra112-v2/candidate-multi-arch.log)

The gate requires `MODEL1`, H64, main lengths, `B=24..30`, `s_q=1`, K128/K512, the extra bank, selectors and lengths, split scratch and 64 parts on gfx938. Unset or `0` selects stock, as do other shapes and explicit no-split. The host picks the launch before capture. Existing graph handles replay the kernel they captured. The new code object requires loading the rebuilt extension and recapturing affected graph buckets. Roll back with the switch off and stock recapture. [Dispatch](../_lanes/TRA-112-v2/flashmla/csrc/gfx93/decode/sparse_fp8/splitkv_mla.cuh#L925)

Read-only reference inspection covered `origin/dsa-mls-fp8-pv` at `7dc7a5d` for MLS prefill FP8 math, `origin/feat/fp8-sparse-decode-h32` at `3b17dc1` for H32 admission and `origin/msa_opt_decode` at `9a06b72` for MSA staging. The in-tree HS8/GPF kernels specialize a fixed-split V3.2 route. The selected producer keeps the serving D512 two-bank FP8 cache and BF16 attention math.

## Savings estimate

A **1.5 ms** producer reduction requires about **39.5 µs per eligible launch** if all 38 long launches admit the specialization. That is **89.4 µs** per long launch versus the measured 128.9 µs. A full K128+K512 replay under the archived planner has 48 active parts at B24 and 50 at B30. With four head CTAs per part, nominal scratch operands removed are up to **15.7–16.4 MB** per launch before caching, assuming each static spill load/store executes once per active CTA. An illustrative effective scratch rate of 0.25–0.30 TB/s and 8 µs of incremental LDS/occupancy cost put the saving at **1.7–2.2 ms per 38 launches**. At 0.40 TB/s the same model gives about 1.2 ms. The effective rate, LDS cost, eligible launch count and overlap are unmeasured. This is a qualification target, with zero measured candidate speedup or service TPOT improvement so far. [Archived planner](../_lanes/TRA-112-v2/adapter-das/hcu_adapter/kernels/mla_native_plan_triton.py#L135)

## Verification and Wave-2 commands

Base `07ceff18e5a4c673b0162475f43e839c4db2ebbf`. Patch SHA-256 `401e9d3bb283f5258b87e9b410c8e6996833a709c39de92e2b4adbcb720a01a9`. `git diff --check`, `git apply --check --index` on a clean tree exported from that base, apply/reverse checks and byte-for-byte source comparison passed. `py_compile` and `test_tra112_v2.py --trace` passed. The CPU test compiles the actual shape predicate and Q read expressions, checks all 8,192 Q elements and every FP32 write coordinate, and verifies the routing neighborhood in six complete graphs. PyTorch 2.13.0 constructed and mutated all nine probe fixtures on CPU. The H64 HIP translation unit assembled on DTK 26.10/AICC for gfx938, gfx936 and gfx928. The new kernel body assembles on gfx938 and produces an empty stub on the fallback architectures. The local cards report gfx936. Device execution, a complete linked candidate extension, graph correctness and performance qualification are pending. No nmz10 GPU access was used. [CPU and GPU test](test_tra112_v2.py)

From `workspace/issue/history/development/`, run the following in an isolated Wave-2 container with the intended serving PyTorch, DTK/AICC and GPU runtime. Set `wave2_tmp` to its scratch directory.

```bash
lane="$PWD/_lanes/TRA-112-v2/flashmla"
adapter="$PWD/_lanes/TRA-112-v2/adapter-das"
handoff="$PWD/TRA-112-v2"
build="$wave2_tmp/flashmla-tra112-v2"

git clone --no-checkout "$lane" "$build"
git -C "$build" checkout --detach 07ceff18e5a4c673b0162475f43e839c4db2ebbf
git -C "$build" submodule update --init --recursive csrc/cutlass/cutlass_3.2.1
git -C "$build" apply --check --index "$handoff/flashmla-producer.patch"
git -C "$build" apply --index "$handoff/flashmla-producer.patch"
(cd "$build" && FLASH_MLA_BF16_TYPE=1 python3 setup.py build_ext --inplace)
PYTHONPYCACHEPREFIX="$build/build/pycache" python3 -m py_compile "$handoff/test_tra112_v2.py"
python3 "$handoff/test_tra112_v2.py" --flashmla-root "$build"
```

The standalone GPU probe is ready for the Wave-2 operator. Set `HIP_VISIBLE_DEVICES` to expose one assigned 64-CU gfx938 card. Run with the archived Adapter planner for trace matching, or omit `--adapter-root` to exercise the native planner for every case.

```bash
HIP_VISIBLE_DEVICES="$wave2_device" python3 "$handoff/test_tra112_v2.py" \
  --flashmla-root "$build" --gpu --adapter-root "$adapter" \
  --profile-dir "$wave2_tmp/tra112-v2-graph-traces"
```

The probe captures switch-off and switch-on graphs and checks bitwise output/LSE plus live scheduler fields and split prefixes against stock eager. It modifies Q, lengths and selectors in place between replays and verifies producer symbols with the host switch reversed. Its target cases use B24/B30 and K512. Fallbacks cover B23, H32, `s_q=2`, SWA-only, K2048, absent extra lengths and explicit no-split. It prints standalone unprofiled replay timing and separately profiled producer duration. A matched serving graph is required to count eligible layers and check the 1.5 ms target. Use model accuracy before unprofiled service TPOT qualification.
