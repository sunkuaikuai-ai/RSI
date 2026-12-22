# TRA-109-v4 Summary: Native gfx938 HIP INT8 MFMA W8A8 GEMM

## Root Cause & Architecture Design

In the real 8-GPU `nmz10` `dp1 M=30` trace (`50.48 ms` Target Graph), the 210 INT8 `scaled_mm` calls took `7.00 ms` (`13.9%`) for ~4.85 GB of INT8 weights due to:
1. Low effective bandwidth on small-M `WO-B`, `SharedGateUp`, `SharedDown`, and `Q/KV-A` under hipBLASLt (`MT96x32x128` / `MT32x32x256`).
2. `WQ-B` (`16384x1536`) running single-K Triton with non-SLC/unvectorized weight pressure across 256 N-tiles.
3. Prior `TRA-109-v3` Triton Split-K launched 288-320 CTAs across 64 CUs + Stage-2 reduction, starving concurrent `TRA-121` Split-K Router on `main_stream` when `SharedGateUp`/`SharedDown` ran on `aux_stream`.

### `TRA-109-v4` Solution (Adapter-Only, Zero `vllm-hcu` Changes)

Implemented native `gfx938` HIP INT8 MFMA W8A8 GEMM kernels in `hcu_adapter/kernels/int8_hip_gemm.hip` and `hcu_adapter/kernels/int8_hip_gemm.py`, wired cleanly into `hcu_adapter/bridges/vllm_scaled_mm.py` with kill switch `HCU_INT8_HIP_GEMM=1` (default ON, `=0` disables and falls back to `TRA-109-v3.1`).

Key kernel techniques (`__builtin_amdgcn_mfma_i32_16x16x32i8`):
- **In-CTA Cooperative Split-K (`v30_ck_2buf` / `v30_ck_1buf`)**: `4` warps (`WARPS_K=4`) split `K` inside the same CTA and reduce `int32` accumulators in LDS (`ck_reduce_store_epilogue`), eliminating Stage-2 Split-K kernel launches (`0` Stage-2 overhead) while keeping CTA counts disciplined (`96-132` CTAs for `N=1792..5120`) so concurrent `TRA-121` Router is never starved.
- **High-Occupancy Wide-N MFMA (`v30_h4_occ3`)**: `BN=64`, `BK=256`, `2-ks` register pairing (`wf[2][NT]`), 0-bank-conflict LDS (`rd_nobc_256`), coalesced `u32x4` BF16 epilogue store, `VGPR=61` (`Occ=4` at `BM=16`) / `VGPR=77` (`Occ=3` at `BM=32`), tunable `SLC` (`buffer_load_dwordx4 slc` for `WQ-B_16k`/`WQ-B`, non-SLC for `EngramWKV`/`LMHead`).
- **Native Epilogue**: Per-token `float32` `sa`, per-channel `float32` `sw`, and optional 1D contiguous `bfloat16`/`float32` `bias` fused directly before BF16 conversion.
- **Regime-Gated Dispatch (`select_kernel_id`)**:
  - `M <= 16`: `k0` (`ck2b_16`), `k1` (`ck2b_32`), `k2` (`ck2b_48`), `k3` (`h4_64_s1`), `k4` (`h4_64_s0`).
  - `17 <= M <= 32`: `k5` (`ck2b_16`), `k6` (`ck2b_32`), `k7` (`ck2b_48`), `k8` (`h4_64_s1`), `k9` (`h4_64_s0`).
  - `33 <= M <= 48`: `k7` (`1920 < N <= 2560, K >= 2048`), `k12` (`m48_ck1b_64`, `N >= 24576, K >= 2048`), `k13` (`m48_h4_64_s1`, `N >= 10240, K >= 1536`); `N <= 8192` non-2112 shapes fall back to faster `hipBLASLt`.
  - Narrow (`N < 512`, e.g., `Indexer_128`) and single-`BK` (`K < 512`, e.g., `MarkovHead 129280x256`) fall back automatically to `hipBLASLt` / `TRA-109-v3.1` Triton.
  - `vllm_scaled_mm.py` admits `1 <= M <= 48` (keeping `M > 48` on `hipBLASLt`/`TRA-109-v3.1`).
- **`SharedGateUp + ClampedQuant` decision**: Left unfused (`vllm-hcu` untouched beyond `TRA-109-v3.1`, zero conflict with `TRA-121`/`TRA-122`/`TRA-108-dbo`, so no `vllm-hcu.patch` needed). Standalone `SharedGateUp (4608,5120) + lightop.fuse_silu_mul_clamp_quant + SharedDown (5120,2304)` already executes in `6.723 ms` (`M=24`, `42.02 us/layer`) and `6.901 ms` (`M=30`, `43.13 us/layer`) over 160 layers (`AuxSolo`), and dynamic per-token absmax quant across 2304 columns requires cross-warp reduction sync (`~2.5-3 us`).

## Verification Results (`nmz30` `HCU[6]`, container `vllm_033_1126_laibao`)

All measurements below were collected after final code edits, logged in [`gpu_bench.log`](file:///public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/decode-issue-rsi-20261204/workspace/issue/history/development/TRA-109-v4/gpu_bench.log).

### Gate 1: Compiler Resource Usage, ABI & Code Object
- Flags: `-std=c++17 -O3 -shared -fPIC --offload-arch=gfx938 -mcode-object-version=6 -D_GLIBCXX_USE_CXX11_ABI=1 -Rpass-analysis=kernel-resource-usage`
- All 14 compiled kernels (`kernel_id 0..13`): **`VGPRs Spill: 0`**, **`SGPRs Spill: 0`**, **`ScratchSize [bytes/lane]: 0`**, exported C symbol `hcu_int8_hip_run`.
- Key VGPR/Occ metrics: `m16_ck2b_16 VGPR=39 Occ=4`, `m16_h4_64 VGPR=61 Occ=4`, `m32_h4_64 VGPR=77 Occ=3`, `m32_ck2b_48 VGPR=110 Occ=2`, `m48_ck1b_64 VGPR=98 Occ=2`.

### Gate 2: Contracts, Kill Switch, Live Bridge & Parity
- **Cold-capture guard**: `try_hip_scaled_mm` returns `None` and leaves `_LIB_CACHE = None` when `torch.cuda.is_current_stream_capturing()` is `True`.
- **Kill switch**: `HCU_INT8_HIP_GEMM=0` disables native HIP GEMM and falls back cleanly in `vllm_scaled_mm`.
- **Live `vllm_scaled_mm` bridge**: Passed at `M=1, 24, 30, 48` with `bias=None`, `bias=bf16`, and `HCU_INT8_HIP_GEMM=0` fallback.
- **Adapter-DAS pytest contracts** (post-final-edit): `test_vllm_scaled_mm_bridge.py` (`14/14` passed), `test_int8_scaled_mm_capture_contract.py` (`5/5` passed), and `TRA-109-v3/test_tra109_v3.py` Tests 1 & 2 (`81/81` + `M=1,64` parity, `PIECEWISE=820/820`, `Target FULL=40/40`, `Draft FULL=19/19`).
- **Exhaustive Parity (`280/280` checks)**: 14 shapes (`Q/KV-A_1792/2112`, `Indexer_128`, `IndexerWQB`, `SharedDown`, `SharedGateUp`, `WO-B`, `eh_proj`, `WQ-B_16k`, `EngramWKV`, `WQ-B`, `MarkovHead`, `LMHead`, unaligned `Edge_N500`) x 10 `M` values (`[1, 6, 12, 18, 24, 30, 32, 42, 48, 64]`) x `bias` (`None`, `bf16`, `fp32`), with `-128..127` bounds: `<= 1 BF16 ULP` vs both FP32 reference (`max_diff_vs_fp32=0.000000`) and `hipBLASLt` (`0` mismatches, `0` NaN/Inf).

### Gate 3: Cold-L2 HIP Graph Benchmark (`us/call` & 210-call 40L Target Totals)

| Shape (N, K) | M=12 v3.1 / v4 | M=24 lt / v3.1 / v4 | M=30 lt / v3.1 / v4 | M=48 v3.1 / v4 | M=30 v4 BW |
|---|---:|---:|---:|---:|---:|
| `Q/KV-A_1792 (1792, 5120)` | 11.91 / 11.85 | 13.14 / 13.17 / 14.22 | 13.35 / 13.34 / 14.38 | 15.43 / 15.42 (`fb`) | 638.1 GB/s |
| `Q/KV-A_2112 (2112, 5120)` | 12.65 / 13.19 | 17.40 / 17.37 / **17.03** | 17.55 / 17.56 / **17.19** | 23.31 / **21.72** | 628.9 GB/s |
| `IndexerWQB (4096, 1280)` | 9.69 / **7.58** | 10.32 / 10.34 / **8.94** | 10.28 / 10.26 / **9.12** | 11.55 / 11.48 (`fb`) | 574.9 GB/s |
| `SharedDown (5120, 2304)` | 14.43 / **12.73** | 16.07 / 16.13 / **14.88** | 16.05 / 16.01 / **15.71** | 18.55 / 18.53 (`fb`) | 751.0 GB/s |
| `SharedGateUp (4608, 5120)` | 22.43 / **20.05** | 27.01 / 26.96 / **24.21** | 27.04 / 27.25 / **24.59** | 30.32 / 30.32 (`fb`) | 959.6 GB/s |
| `WO-B (5120, 8192)` | 33.72 / **31.28** | 39.44 / 40.44 / **34.88** | 40.16 / 40.56 / **35.12** | 42.52 / 42.60 (`fb`) | 1194.3 GB/s (69.4%) |
| `eh_proj (5120, 10240)` | 39.36 / **37.44** | 49.16 / 49.68 / **42.20** | 49.60 / 50.48 / **42.68** | 55.04 / 55.00 (`fb`) | 1228.4 GB/s (71.4%) |
| `WQ-B_16k (16384, 1536)` | 21.09 / **20.11** | 29.47 / 29.01 / **22.53** | 30.27 / 30.29 / **23.01** | 31.31 / **27.39** | 1093.5 GB/s (63.6%) |
| `EngramWKV (25600, 6144)` | 107.16 / **97.76** | 151.32 / 118.52 / **107.56** | 132.68 / 118.84 / **107.44** | 153.64 / **116.68** | 1463.9 GB/s (85.1%) |
| `WQ-B (32768, 1280)` | 31.72 / 32.40 | 49.40 / 35.20 / 36.84 | 48.84 / 35.48 / 37.52 | 43.32 / 44.16 (`fb`) | 1117.9 GB/s (65.0%) |
| `LMHead (129280, 5120)` | 389.28 / **387.76** | 661.60 / 402.24 / **402.16** | 664.08 / 404.88 / 404.96 | 497.44 / **437.92** | 1634.5 GB/s (95.0%) |

- **210-call 40L Target (`nmz10` trace shape mix: `40*(Q/KV-A_2112 + WQ-B_16k + WO-B + SharedGateUp + SharedDown) + 8*Indexer_128 + 2*EngramWKV`, 4.852 GB, roof 2.821 ms @ 1720 GB/s)**:
  - `M=12`: `hipBLASLt 4.473 ms` | `v3.1 4.451 ms` | **`v4 4.155 ms`** (`+0.297 ms` vs `v3.1`, `1168.0 GB/s` / `67.9%` roof)
  - `M=24`: `hipBLASLt 5.542 ms` | `v3.1 5.498 ms` | **`v4 4.821 ms`** (`+0.677 ms` vs `v3.1`, `+0.721 ms` vs `lt`, `1006.5 GB/s` / `58.5%` roof)
  - `M=30`: `hipBLASLt 5.570 ms` | `v3.1 5.570 ms` | **`v4 4.904 ms`** (`+0.665 ms` vs `v3.1`, `+0.666 ms` vs `lt`, `989.4 GB/s` / `57.5%` roof; **`-2.10 ms`** vs real `nmz10` 8-GPU trace `7.00 ms` where `WO-B+SharedGateUp+SharedDown` took `4.30 ms -> 3.017 ms` and `WQ-B_16k` took `1.65-1.75 ms -> 0.920 ms`)
  - `M=48`: `hipBLASLt 6.225 ms` | `v3.1 6.211 ms` | **`v4 5.919 ms`** (`+0.292 ms` vs `v3.1`)
- **210-call 40L Target (`TP-Decode` mix: `Q/KV-A_1792 + WQ-B_32k + IndexerWQB`, 5.495 GB)**:
  - `M=12`: `v4 4.589 ms` vs `v3.1 4.860 ms` (`+0.271 ms`)
  - `M=24`: `v4 5.288 ms` vs `v3.1 5.596 ms` (`+0.308 ms`)
  - `M=30`: `v4 5.380 ms` vs `v3.1 5.626 ms` (`+0.245 ms`)
  - `M=48`: `v4 6.367 ms` vs `v3.1 6.405 ms` (`+0.039 ms`)
- **5-step Varying-Input HIP Graph Replay (`M=30`, 8 Decode shapes)**: `0 B` allocation delta (`memory_allocated` unchanged across all 5 steps), `100%` bit-exact vs eager execution.

### Gate 4: Synchronized Dual-Stream `TRA-121` Router Non-Starvation (`nmz30 HCU[6]`)
Reproduces 40L `TRA-121` Split-K Router (`main_stream`, 5 consecutive replays) strictly overlapped inside a 160L `SharedGateUp + lightop.fuse_silu_mul_clamp_quant + SharedDown` saturation window (`aux_stream`) after a 40L pre-warm synchronization event:

| Case | Router Solo (40L) | Backend | AuxSolo (160L) | AuxConc [window] | Router5xAvg [window] | DualGraph |
|---|---:|---|---:|---|---|---:|
| `M=24` | `0.355 ms` | `v3.1 hipBLASLt` | `7.178 ms` | `7.831 ms [1.86..9.69]` | `0.734 ms [1.88..5.58]` (`+0.379`) | `7.838 ms` |
| `M=24` | `0.355 ms` | `v3.1 Triton` | `8.253 ms` | `9.629 ms [2.10..11.73]` | `0.776 ms [2.12..6.03]` (`+0.421`) | `9.551 ms` |
| **`M=24`** | `0.355 ms` | **`v4 HIP GEMM`** | **`6.723 ms`** | **`7.608 ms [1.75..9.36]`** | **`0.583 ms [1.76..4.71]` (`+0.229`, `-0.150 vs lt`)** | **`7.590 ms`** |
| `M=30` | `0.359 ms` | `v3.1 hipBLASLt` | `7.232 ms` | `7.881 ms [1.88..9.76]` | `0.740 ms [1.90..5.63]` (`+0.381`) | `7.885 ms` |
| `M=30` | `0.359 ms` | `v3.1 Triton` | `8.853 ms` | `10.244 ms [2.30..12.54]` | `0.799 ms [2.32..6.35]` (`+0.441`) | `10.128 ms` |
| **`M=30`** | `0.359 ms` | **`v4 HIP GEMM`** | **`6.901 ms`** | **`7.689 ms [1.81..9.50]`** | **`0.641 ms [1.82..5.06]` (`+0.282`, `-0.099 vs lt`)** | **`7.704 ms`** |

Both `Aux` (`SharedMLP`) AND concurrent `TRA-121` Router AND unified `DualGraph` are faster with `TRA-109-v4` than both `TRA-109-v3.1` (`hipBLASLt`) and `TRA-109-v3.1` (`Triton`) at `M=24` and `M=30`.

## Deliverables & Hygiene
- Directory: `/public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/decode-issue-rsi-20261204/workspace/issue/history/development/TRA-109-v4/`
  - [`adapter-das.patch`](file:///public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/decode-issue-rsi-20261204/workspace/issue/history/development/TRA-109-v4/adapter-das.patch) (`git apply --check` passed on clean `adapter-das@bc0e00da`; byte-for-byte equivalent to `TRA-109-v3.1 + adapter-das_inc.patch`)
  - [`adapter-das_inc.patch`](file:///public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/decode-issue-rsi-20261204/workspace/issue/history/development/TRA-109-v4/adapter-das_inc.patch) (`git apply --check` passed on top of `TRA-109-v3.1/adapter-das.patch`)
  - [`test_tra109_v4.py`](file:///public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/decode-issue-rsi-20261204/workspace/issue/history/development/TRA-109-v4/test_tra109_v4.py)
  - [`gpu_bench.log`](file:///public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/decode-issue-rsi-20261204/workspace/issue/history/development/TRA-109-v4/gpu_bench.log)
  - [`SUMMARY.md`](file:///public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/decode-issue-rsi-20261204/workspace/issue/history/development/TRA-109-v4/SUMMARY.md)
  - No `vllm-hcu.patch` / `vllm-hcu_inc.patch` emitted (no `vllm-hcu` changes needed beyond `TRA-109-v3.1`).
- Main repos (`feat/decode/{vllm-hcu,adapter-das}`, `feat/decode-issue-rsi-20261204/{vllm-hcu,adapter-das,kernels/*}`): untouched (`git status --short` empty).
- `nmz30 HCU[6]` VRAM use after all tests: `0%`.
