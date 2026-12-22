# TRA-114 Decode mHC

`adapter-das.patch` is based on `a625e68f65b3170516321d0a6d7059124a37c7a8`. It changes the existing gfx938 Triton boundary module. The boundary, AITER dispatcher, and vLLM bridge in the trace checkout match that base byte for byte.

## Trace

TRA-108 aux rank 0, trace `B7D409726C78430386DB2E03999401CB`, HIP graph correlation `21663`. The target graph spans **61.276103 ms** from its first kernel start to its last kernel end. The enclosing profiler annotation is `execute_context_0(0)_generation_5(30)`, external ID `8598`. Sum GPU kernel durations with that correlation for the breakdown below. The task's small-op bucket is 931 launches and 8.78 ms. [Trace](/public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/decode-issue-rsi-20261204/workspace/ifb/d/rsipod_live/20261208_000649_KzhrDr/item24-verify/isolated-tra108/workspace/ifb/d/rsipod_live/20261208_003148_S5J3EM/torch_profiler/dp0_pp0_tp0_dcp0_ep0_rank0.1796662429884259507.pt.trace.json.gz) · [Graph selection](/public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/decode-issue-rsi-20261204/workspace/ifb/d/rsipod_live/20261208_000649_KzhrDr/item24-verify/comparison.json)

| Kernel | Stream 101 | Stream 551 | Total duration | Mean |
| --- | ---: | ---: | ---: | ---: |
| `_boundary_partials` | 76 launches, 1.302802 ms | 1 launch, 0.016959 ms | **1.319761 ms** | 17.140 µs |
| `_mix_reduce` | 76 launches, 1.169202 ms | 1 launch, 0.016159 ms | **1.185361 ms** | 15.394 µs |
| mHC pair | 152 launches | 2 launches | **2.505122 ms** | 32.534 µs per pair |
| `_mask_copy_native_mla` | 39 launches | 1 launch | 0.242518 ms | 6.063 µs |
| `_inverse_rope_gptj_kernel` | 39 launches | 1 launch | 0.399640 ms | 9.991 µs |

The mHC kernels account for about 28.5% of the small-op duration. All 77 partial/reduce pairs are adjacent on their respective streams, with effectively zero visible gap at trace resolution. The MLA pair costs 0.642158 ms. The serving preflight refused the existing MLA fusion on all eight ranks after one BF16 output byte differed for `M=42` and 128 heads. [Serving log](/public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/decode-issue-rsi-20261204/workspace/ifb/d/rsipod_live/20261208_000649_KzhrDr/item24-verify/isolated-tra108/workspace/ifb/d/rsipod_live/20261208_003148_S5J3EM/vllm_server.log:686)

## Cause and change

- For `M=30..42`, the first stage uses two or three 16-row tiles and 80 hidden slices of 64 elements. Each CTA processes four residual copies, performs four IEEE FP32 dot products, and writes partial projection and square sums. Those partials occupy 240–336 KB per call. A single CTA owns only one hidden slice, so an in-CTA Sinkhorn would require a different projection decomposition. An offline 128-element tile doubled projection LDS from 8 to 16 KiB on gfx942. The candidate uses the 64-element tile to retain 160–240 independent CTAs.
- The reducer has one CTA per row. The base uses four waves for the 80-way reduction, stores and reloads 24 FP32 values per row through global scratch, then runs the serial 4×4 Sinkhorn. With Post, default tiling, and `eps=1e-6`, the candidate handles `M=30..42` with one wave and no scratch. It retains the initial softmax and column division. Each remaining row or column normalization multiplies by `rsqrt(sum²)` for its positive, epsilon-bounded denominator. This can change FP32 rounding. Offline gfx942 compilation removed the reducer's 256 B of LDS and reduced static division-fixup instructions from 42 to 4.
- The first stage also writes the BF16 first residual copy directly to `layer` when `previous=None`, fusing the standalone clone. The selected graph had no copy between its recorded mHC pairs, so its savings estimate excludes this case.
- Under AITER auto-split, the existing bridge already prefers the Triton boundary at eligible `M<=64`, including when Mega mHC is present. Mega computes a normalized output this seam would discard before launching collapse. The candidate operates inside the boundary with the existing BF16 Post and collapse rounding points.

A **0.15–0.39 ms** reduction in rank-0 kernel duration is the planning estimate, assuming the reducer saves 2–5 µs on each of 77 calls. The baseline reducer averages 15.394 µs. Actual gfx938 latency, Graph replay, and TPOT remain unmeasured.

## Hot swap and verification

Use the full patched source of `hcu_adapter.kernels.mhc_boundary_triton` as one worker module in the RSIPod plan, with `targets: "auto"`, `rebuild: ["recapture"]`, and `recapture: {"modes": ["FULL"]}`. The plan pairs the loaded `boundary` body and the existing Triton definitions. RSIPod rebuilds `_mix_row` and `_boundary_partials` in place and invalidates the dependent `_mix_reduce` specialization. The tensor ABI, op registrations, and function signatures are identical, and the forward uses shape and scalar metadata. `undo` restores the previous code and recaptured Graph state through the same transaction machinery.

- `py_compile`, `git diff --check`, and `git apply --check --cached` passed against an index identical to base HEAD.
- All 3 tests in `test_tra114.py` passed in 66.4 s with Python 3.11, PyTorch 2.12.1+cpu, and Triton 3.9.0. The checks cover CPU dispatch, shapes and dtypes, both collapse paths, and interpreted Triton math versus the base and a FP64 gate reference. The BF16 outputs match bitwise, and the FP32 gates pass with `atol=2e-6` and `rtol=1e-5`. The CPU test uses PyTorch round-to-nearest BF16 conversion because the interpreter truncates some casts. `TRA114_ADAPTER_REPO` overrides the default lane checkout.
- A local RSIPod commit and undo using real Triton JIT objects verified in-place rebuild, dependent cache-key invalidation, and restoration. The local upstream compiler supports the gfx942 comparison target. gfx938 code generation and FULL Graph recapture were outside the local checks.
