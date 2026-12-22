# TRA-112-v3 Summary: Sparse FP8 FlashMLA + FP4 Indexer + Multi-CTA Vectorized Top-512

- **Hardware**: `nmz30` `HIP_VISIBLE_DEVICES=7` (`BW1100`, `gfx938:sramecc+:xnack-`, 64 CUs, 4 SIMDs/CU, 64 KiB LDS/CU) inside container `vllm_033_1126_laibao`.
- **Target Workload**: DeepSeek V4.1-Flash DSpark 5-step speculative decode (`s_q=6`, `bs=1..8` -> `M=6..48`, `H_q=64`, `D_qk=512 = 448 FP8 + 64 BF16 RoPE`, `584 B/tok`, `K_main=128 + K_extra=512 = 640`, FP4 Indexer `H=32`, `D=128`, `128K` context, Top-512 selection).
- **Base Commits** (isolated clones under `_lanes/TRA-112-v3/`; main repos verified 100% clean):
  - `kernels/flashmla`: `07ceff18` -> [flashmla.patch](file:///public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/decode-issue-rsi-20261204/workspace/issue/history/development/TRA-112-v3/flashmla.patch) (`git apply --check` OK)
  - `kernels/lightop`: `c43e7fc7` -> [lightop.patch](file:///public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/decode-issue-rsi-20261204/workspace/issue/history/development/TRA-112-v3/lightop.patch) (`git apply --check` OK)
  - `adapter-das`: `bc0e00da` -> [adapter-das.patch](file:///public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/decode-issue-rsi-20261204/workspace/issue/history/development/TRA-112-v3/adapter-das.patch) (`git apply --check` OK)
- **Verification Harness & Raw Log**:
  - [test_tra112_v3.py](file:///public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/decode-issue-rsi-20261204/workspace/issue/history/development/TRA-112-v3/test_tra112_v3.py)
  - [gpu_bench.log](file:///public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/decode-issue-rsi-20261204/workspace/issue/history/development/TRA-112-v3/gpu_bench.log) (median of 5 × 500 HIP Graph replays)

---

## 1. Root Causes & Architectural Changes

### Track 1 — Sparse FP8 FlashMLA (`kernels/flashmla`, `MODEL1 H64`)
- **Root Causes in Stock `07ceff18`**:
  1. `splitkv_mla_fp8_sparse_kernel<MODEL1, 64>` spilled 10–40 VGPRs and planned 200 CTAs at `bs=5` (`M=30`), creating 4 uneven CTA waves on 64 CUs plus a `~12 us` separate split-KV combine pass (`138.89 us/layer` at `bs=5`).
  2. Each query token reloaded KV independently even across 64 heads (`64` heads / 1 KV head) and `s_q=6` draft tokens.
- **Implemented Optimizations** ([model1_h64_opt.cuh](file:///public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/decode-issue-rsi-20261204/workspace/issue/history/development/_lanes/TRA-112-v3/flashmla/csrc/gfx93/decode/sparse_fp8/model1_h64_opt.cuh), `sparse_decode.h`, `combine.cu`):
  1. **Zero-Spill Register-Resident-Q Pipelined Kernels**:
     - `G1_Pipe` (256T, 229 VGPRs, 0 spills, 2 CTAs/CU): inter-block `pfA` global prefetch + `lgkmcnt`-only VMCnt-preserving `M1GroupSoftmax` / `m1_group_convert_p` barriers (avoids `aicc` `__syncthreads()` `vmcnt(0)` stalls).
     - `Hs8_ParPipe` (512T, 251 VGPRs, 0 spills, 38 KiB LDS): 2 wave-groups share each loaded KV block with 2-way parallel load+dequant and direct `buffer_load_dwordx4 ... lds` Q load (`lds_direct_copy_q`, both groups staged simultaneously in 32 KiB `smem_v`), eliminating `num_splits > 1` combine overhead at `bs=4..5` regardless of index overlap (0–100%).
     - `Sq3_ParPipe` (768T, 256 VGPRs, 0 spills): 3-way parallel load+dequant sharing each KV block across 3 query tokens of an `s_q=6` request, wired with a zero-union broadcast fast path when `stride_indices_s_q == 0` (plus lock-free 4096-slot `build_sq6_kv_union_kernel` for explicit union modes).
  2. **Zero-LDS Wave-Local Combine** (`combine.cu`): wave-local reduction + packed `uint2` BF16 stores for `USE_SPLIT_KV=true, num_splits <= 64` (0 VGPR spills).
  3. **Auto-Dispatch Policy (`FLASH_MLA_MODEL1_OPT=6`, default; `0`=stock kill switch)**: selects optimal kernel + split count for 64-CU `gfx938` (`bs=1..2`: `G1_Pipe` split-KV; `bs=4..5`: `Hs8_ParPipe` `s=1` / zero-combine; `bs=6..8` broadcast `s_q=6`: `Sq3_ParPipe` zero-union).

### Track 2A — FP4 Indexer (`kernels/lightop`, `paged_mqa_logits_fp4.cu`)
- **Root Causes in Stock `c43e7fc7`**:
  1. `fp4_paged_logits_row_reuse<32, false>` grouped only `Rows=2` per KV read (`3×` redundant KV HBM reads & FP4->FP8 decodes for `s_q=6`), capped `max_ctas=128` for `routes < 32`, used `228 VGPRs` + `37 SGPR spills`, had only `HT=2` accumulators per `k` slice (MFMA RAW latency stalls), and issued strided 16-lane FP32 stores.
- **Implemented Optimization** (`fp4_paged_logits_req_gfx938<H, R, Persistent, QInLds>`):
  - **Request-Level `s_q=6` VGPR-Resident `R6_REG` Kernel** (`<32, 6, true, false>` default, `LIGHTOP_FP4_REQ6=0` kill switch):
    - Holds all 6 query tokens' pre-scaled FP8 `q` (`reg_qf8[6][2][4]`) in VGPRs (0 LDS `q` reads, `856 B` LDS total, `248 VGPRs`, **0 VGPR spills**, **0 B scratch**).
    - Reads each 64-token FP4 KV page **ONCE** from HBM (`6×` KV bandwidth reuse vs single-row, `3×` vs stock `Rows=2`) and decodes `k8[4]` **ONCE** per tile (`2×` fewer `fp4_to_fp8` VALU ops).
    - Computes the 6 query rows in two `C=3` chunks with **6-way interleaved `floatx4 acc[3][2]`** MMAC accumulators (eliminating MFMA RAW latency stalls) and emits 64-lane coalesced FP32 stores.
    - Retains exact inline BF16 + subnormal-shift fallback for edge scales (`0, 1, 255`, span `> 11`) -> **100% bit-exact parity** (`abs = 0.0`) with stock on both persistent and grid paths across `H=16, 32, 64`.

### Track 2B — Multi-CTA Vectorized Top-512 + Fused Native Output (`kernels/lightop` + `adapter-das`)
- **Root Causes in Stock `c43e7fc7` + `bc0e00da`**:
  1. `_topk_live_scores` (Triton) allocated, read, and wrote a `15.73 MB` FP32 scratch matrix (`31.5 MB` HBM traffic, `30–37 us`) solely to apply a 4-instruction bit map (`NaN -> +inf`, `±0 -> -0`, `+x -> bits-1`) and zero `offsets`.
  2. `adaptive_topk_kernel<512>` launched only `grid = M` CTAs (`30` CTAs on 64 CUs -> >50% GPU idle), used scalar `float` loads, and disabled `retry_proposal` for `gridDim.x > 6` (causing slow scalar `coarse_select` fallbacks on skewed FP4 logits: `~430–500 us` in repro / `~89 us` on easy serving distributions).
  3. `_topk_native_output` (`9.4–10 us`) launched a separate Triton kernel that randomly gathered 512 FP32 values back from global memory to sort descending and subtract `starts`.
- **Implemented Optimization** (`adaptive_topk.h`, `fuse_topk_transform.cu`, `export.cpp`, `fuse_topk_transform.py`, `indexer_topk_lightop.py`; `LIGHTOP_FAST_TOPK512=0` kill switch):
  - **3-Stage HIP-Graph-Safe Multi-CTA Vectorized Top-512** (`fast_topk512_proposal_kernel` -> `fast_topk512_compact_kernel` -> `fast_topk512_finalize_kernel`):
    1. **Proposal** (`256T`, `39 VGPRs`, `0` spills, `2.1 KiB` LDS, `Occ=6`): samples `1024` `float4` chunks (`4096` samples in only `1024` cache lines = `4×` less HBM) targeting `1600` candidates in `[512, 3072]` (>5σ safety margin on both bounds) with 2-pass leading-byte-skipping radix select.
    2. **Multi-CTA Vectorized Compact** (`grid=(S, rows)` filling all 64 CUs with `256+` CTAs, `256T`, `43 VGPRs`, `0` spills, `56 B` LDS, `Occ=5`): `2× float4` unrolled streaming scan with 1-instruction `!(x <= pivot_f)` normal-pivot fast path and per-thread register buffering (`my_k[4]`, **zero atomics/ballots/barriers inside the scan loop**, 1 global `atomicAdd` per CTA!).
    3. **Register-Resident Finalize + Zero-Gather Fused Native Output** (`512T`, `36 VGPRs`, `0` spills, `11.4 KiB` LDS, `Occ=7`): holds all `<= 3072` candidates in registers (`rk[6], ri[6]`), skips shared leading bytes, breaks ties by exact smallest logical ID, and for `select_topk` (`OutputMode=2`) inverts `fast_key -> _radix_key` directly in registers (zero global gathers except rare `±0.0f`) + 512-thread wave64-shuffle bitonic sort.
  - Eliminates `_topk_live_scores`, the `15.73 MB` intermediate `scores` tensor, and `_topk_native_output` in `adapter-das/hcu_adapter/kernels/indexer_topk_lightop.py` (while preserving full compatibility with `FlashTop511DeviceTests` and accelerating `topk_transform_ragged_v2`, `topk_transform_512`, and `select_indexpool_groups`).
- **`_selector_banks` Assessment**: Measured on `nmz30 HCU[7]` at `6.71 us/layer` (`0.054 ms/8L`, `0.269 ms/40L`) across `bs=1..8` — already at the HIP Graph kernel launch floor, so intentionally left untouched.

---

## 2. Verified GPU Results (`nmz30 HCU[7]`, 500 HIP Graph Replays)

### Track 1: Sparse FP8 FlashMLA (`MODEL1 H64`, `K=128+512`, 40 Layers)
| `bs (M)` | Stock 85% Overlap (us) | Opt Auto (us) | Speedup | 40L Save (ms) | Broadcast `s_q=6` Zero-Union (us) | Parity (`max_abs` / `lse`) |
|---:|---:|---:|---:|---:|---:|---|
| 1 (6) | 39.51 | **31.76** | 1.24× | -0.31 ms | 31.91 (1.22×) | `0.0` / `0.0` (bit-exact) |
| 2 (12) | 76.37 | **52.04** | 1.47× | -0.97 ms | 51.60 (1.47×) | `4.9e-4` / `4.8e-7` |
| 4 (24) | 101.84 | **72.25** | 1.41× | -1.18 ms | 75.22 (1.36×) | `4.9e-4` / `9.5e-7` |
| **5 (30)** | **138.89** | **73.91** | **1.88×** | **-2.60 ms** | **74.27 (1.86×)** | `4.9e-4` / `1.4e-6` |
| 6 (36) | 154.39 | **122.27** | 1.26× | -1.28 ms | **108.29 (1.43×)** | `4.9e-4` / `9.5e-7` |
| 8 (48) | 135.02 | **124.68** | 1.08× | -0.41 ms | **111.34 (1.21×)** | `0.0` / `0.0` (bit-exact) |

- Adversarial suite (disjoint indices, intentional duplicates, partial lengths `73/311`, empty rows `0/0`, `attn_sink=None` & finite): **PASS** (`max_abs=4.9e-4`, `lse=9.5e-7`, `empty_zero=True`).

### Track 2A: FP4 Indexer (`paged_mqa_logits_fp4`, `H=32`, `128K`, 8 Layers)
| `bs (M)` | Stock Mixed FP8 (us) | `R6_REG` Mixed FP8 (us) | Speedup | 8L Save (ms) | Common K Scales (us) | Parity |
|---:|---:|---:|---:|---:|---:|---|
| 1 (6) | 131.08 | **73.63** | 1.78× | -0.46 ms | 122.03 → **68.36** (1.78×) | `abs=0.0`, **bit-exact** |
| 2 (12) | 233.58 | **124.36** | 1.88× | -0.87 ms | 214.53 → **114.84** (1.87×) | `abs=0.0`, **bit-exact** |
| 4 (24) | 436.04 | **219.35** | **1.99×** | -1.73 ms | 397.80 → **201.14** (1.98×) | `abs=0.0`, **bit-exact** |
| **5 (30)** | **535.59** | **273.36** | **1.96×** | **-2.10 ms** | 487.51 → **250.29** (1.95×) | `abs=0.0`, **bit-exact** |
| 6 (36) | 570.09 | **322.25** | 1.77× | -1.98 ms | 518.68 → **293.48** (1.77×) | `abs=0.0`, **bit-exact** |
| 8 (48) | 802.52 | **408.83** | **1.96×** | -3.15 ms | 732.95 → **370.70** (1.98×) | `abs=0.0`, **bit-exact** |

- Adversarial suite (`edge_finite` BF16 fallback + subnormals `0/1`, `edge_nan` `0/1/253/254/255`, non-persistent grid path, `H=16`): **100% bit-exact PASS**.

### Track 2B: Top-512 Chain (`select_topk` End-to-End & `ragged_v2`, `128K`, 8 Layers)
| `bs (M)` | Stock `select_topk` ReLU (us) | Fused `select_topk` ReLU (us) | Speedup | 8L Save (ms) | Gaussian `select_topk` (us) | `ragged_v2` ReLU (us) | Parity |
|---:|---:|---:|---:|---:|---:|---:|---|
| 1 (6) | 403.21 | **45.57** | **8.85×** | -2.86 ms | 286.87 → **40.47** (7.09×) | 372.70 → **39.93** (9.33×) | **bit-exact** |
| 2 (12) | 439.26 | **55.98** | **7.85×** | -3.07 ms | 317.41 → **51.13** (6.21×) | 380.81 → **48.86** (7.79×) | **bit-exact** |
| 4 (24) | 492.12 | **67.41** | **7.30×** | -3.40 ms | 340.47 → **64.14** (5.31×) | 431.14 → **59.68** (7.22×) | **bit-exact** |
| **5 (30)** | **501.77** | **73.37** | **6.84×** | **-3.43 ms** | 350.45 → **66.50** (5.27×) | 431.41 → **64.83** (6.65×) | **bit-exact** |
| 6 (36) | 527.99 | **84.89** | **6.22×** | -3.54 ms | 368.98 → **70.55** (5.23×) | 452.37 → **73.59** (6.15×) | **bit-exact** |
| 8 (48) | 552.95 | **86.84** | **6.37×** | -3.73 ms | 385.09 → **85.75** (4.49×) | 484.81 → **78.21** (6.20×) | **bit-exact** |

- Adversarial suite (`NaN`, `±0.0`, `+min_subnormal`, `-inf`, 100% zero plateau, constant negative plateau, all `-inf`, exact 512th tie, `end - start <= 512`, short rows `0..4097`, unaligned stride `10001`, `valid_lengths=None`, physical pages `topk_transform_512`, `select_indexpool_groups` Top-511, and `test_indexpool_top511_gfx936_admission.py`): **100% bit-exact PASS**.

---

## 3. End-to-End Projected Layer-Scaled Savings (40L FlashMLA + 8L FP4 Indexer + 8L Top-512)

| `bs (M)` | FlashMLA 40L (ms) | FP4 Indexer 8L (ms) | Top-512 8L (ms, Repro) | Combined Repro (ms) | Total Repro Save | Conservative Serving-Trace Save* |
|---:|---:|---:|---:|---:|---:|---:|
| 1 (6) | 1.58 → 1.27 (1.24×) | 1.05 → 0.59 (1.78×) | 3.23 → 0.36 (8.85×) | 5.86 → 2.22 (2.63×) | **-3.63 ms** | — |
| 2 (12) | 3.05 → 2.08 (1.47×) | 1.87 → 0.99 (1.88×) | 3.51 → 0.45 (7.85×) | 8.43 → 3.52 (2.39×) | **-4.91 ms** | — |
| 4 (24) | 4.07 → 2.89 (1.41×) | 3.49 → 1.75 (1.99×) | 3.94 → 0.54 (7.30×) | 11.50 → 5.19 (2.22×) | **-6.31 ms** | — |
| **5 (30)** | **5.56 → 2.96 (1.88×)** | **4.28 → 2.19 (1.96×)** | **4.01 → 0.59 (6.84×)** | **13.85 → 5.74 (2.42×)** | **-8.12 ms** | **~-4.6 ms** (5.40+3.34+1.09 → ~2.87+1.70+0.59 ms) |
| 6 (36) | 6.18 → 4.89 (1.26×) | 4.56 → 2.58 (1.77×) | 4.22 → 0.68 (6.22×) | 14.96 → 8.15 (1.84×) | **-6.81 ms** | — |
| 8 (48) | 5.40 → 4.99 (1.08×) | 6.42 → 3.27 (1.96×) | 4.42 → 0.69 (6.37×) | 16.24 → 8.95 (1.81×) | **-7.29 ms** | — |

*\*Conservative serving-trace projection applies the measured speedups (`1.88×` FlashMLA, `1.96×` FP4 Indexer) and measured absolute `73.37 us` fused Top-512 latency to the serving profile's `5.40 ms` FlashMLA + `3.34 ms` FP4 Indexer + `1.09 ms` (`37+89+10 us × 8L`) Top-512 baseline, yielding `~4.67 ms/step` savings even when stock `adaptive_topk` hits its fast path.*
