# TRA-121: Router GEMM Split-K & 384-Expert Wave64 Top-6

## Executive Summary

TRA-121 replaces two decode router bottlenecks for DeepSeek-V4.1-Flash (`H=5120`, `E=384`, `K=6`, 40 layers) on Hygon BW1100 (`gfx938`, 64 CUs, 8 MB L2, measured HBM copy bandwidth `1697.3 GB/s`) using pure Triton kernels verified on `nmz30` `HIP_VISIBLE_DEVICES=4` (`vllm_033_1126_laibao`):

1. **Part A (Router GEMM `(M, 5120) @ (384, 5120)^T -> FP32`)**: Replaces the 24-CTA serial stagger kernel (which skipped `M=5..31` and all odd `M`) with a 64-CU Split-K Triton kernel covering all `0 <= M <= 256` with 5 runtime-`M` tile tiers.
   - Measured 40-layer Cold-L2 HIP Graph replay at `M=30`: `3.246 ms` (`81.14 us/L`) rocBLAS `MT64x16x32` drops to **`0.371 ms` (`9.28 us/L`, 8.74x speedup)**.
   - Across Decode buckets `M=1..42`, latency is `8.10..9.85 us/L` (`0.324..0.394 ms` / 40L); at `M=48..64`, `10.14..10.46 us/L` (`0.406..0.418 ms` / 40L). Against the production trace `3.977 ms` (`98.98..102.6 us/L`), 40-layer savings are **`~3.56..3.65 ms`**.
   - L1 parity: `max_abs_err = 2.86e-06` vs FP64 reference at amplitude `2.0`, strictly better than rocBLAS (`1.29e-05`), bitwise deterministic, zero NaNs, zero GPU allocations during HIP Graph replay.

2. **Part B (384-Expert Top-6 `noaux_tc`)**: Adds a single-wave register-level `64x6` Triton kernel (`fused_topk_bias_384_k6`) supporting both `sigmoid` and `sqrtsoftplus`, bypassing AITER's `8x32=256` expert cap and PyTorch's `gatherTopK` + `bitonicSort` fallback.
   - Measured 40-layer HIP Graph replay across `M=5..252`:
     - `sigmoid`: `2.46..4.85 ms` (`61.6..121.2 us/L`) drops to **`0.164..0.206 ms` (`4.11..5.15 us/L`, 15.0x..23.5x speedup)**.
     - `sqrtsoftplus`: `2.67..4.98 ms` (`66.8..124.4 us/L`) drops to **`0.180..0.221 ms` (`4.49..5.52 us/L`, 14.9x..22.5x speedup)**, also beating LightOp `moe_fused_gate_sqrtsoftplus_v41_hcu` (`17.50..18.50 us/L`, `0.70..0.74 ms` / 40L) by **3.3x..3.9x**.
   - L1 parity: Exact `topk_ids` match and `max_w_err <= 8.94e-08` vs FP64 reference across all 23 buckets (`M=0, 1, 5, 6..252`), both `int32` and `int64`, plus tie-breaking, signed-zero, extreme `+-35/+-40`, NaN, `is_padding`, `bias_vl`, no-bias, and `renormalize=False` edge cases.

3. **Part C (Optional Fused Router GEMM + Top-6)**: `fused_router_gemm_topk_384_k6` fuses the Split-K Stage-2 reduction directly into the `64x6` Top-6 wave (2 kernels total instead of 3, eliminating intermediate `(M, 384)` logit HBM traffic).
   - Measured 40-layer Cold-L2 total router time at `M=30`: `6.246 ms` (rocBLAS + PyTorch `sqrtsoftplus`) drops to **`0.528 ms`** modular (`13.20 us/L`) or **`0.463 ms`** fused (`11.56 us/L`, **13.5x speedup**, **`-5.783 ms`**; **`~7.3 ms`** saved relative to the `3.98 + 3.80 = 7.78 ms` serving trace).
   - Bitwise identical (`0.0` diff) to sequential Split-K GEMM + Top-6.

---

## Model Config & Real Routing vs `uniform_random` Analysis

Verified directly against `/model/DeepSeek-V4.1-Flash-1017-Channel-INT4-w4a8-wo_a-markov_head-lm_head/config.json`, `vllm` router source, and trace `20261208_132516_p5rfjE`:

- **DeepSeek-V4.1-Flash parameters**: `hidden_size=5120`, `n_routed_experts=384`, `num_experts_per_tok=6`, `num_hidden_layers=40`, `scoring_func="sqrtsoftplus"`, `topk_method="noaux_tc"`, `norm_topk_prob=true`, `routed_scaling_factor=1.5`, `vision_config` enabled (`bias_vl` + 5 image sentinels starting at `129264`). DSpark draft uses `128` experts / `top_k=3` and cleanly falls back to native paths.
- **20 Decode capture buckets** (`serve_d.sh`): `6, 12, 18, 24, 30, 36, 42, 48, 60, 72, 84, 96, 108, 120, 144, 168, 192, 216, 240, 252`.
- **Why `uniform_random` spends `~4.25..4.53 ms` in serving traces**:
  - In `vllm/model_executor/layers/fused_moe/router/routing_simulator_router.py` (`L160-L164`), `uniform_random` ignores real logits and runs `torch.rand(M, 384)` + `torch.topk(..., 6)` + `torch.ones`.
  - In trace `20261208_132516_p5rfjE` (240 layer calls across 6 target graphs), this decomposes into `sbtopk::gatherTopK` (`81.89 us/L`, `3.275 ms`), `bitonicSortKVInPlace` (`11.75 us/L`, `0.470 ms`), `distribution_elementwise` (`7.79 us/L`, `0.312 ms`), and `FillFunctor<float>` (`4.69 us/L`, `0.188 ms`).
  - **Isolation policy**: TRA-121 never modifies or cheats `RoutingSimulatorRouter` (verified explicitly in `test_tra121.py`). Under `uniform_random`, `RoutingSimulatorRouter` keeps its native behavior while Part A still cuts the `3.977 ms` Router GEMM down to `~0.34..0.42 ms`.
- **What happens under real routing (non-simulated)**:
  - **Real `sigmoid` routing**: In `fused_topk_bias_router.py`, AITER's `_aiter_get_num_expert_group(384)` exceeds AITER's `8x32=256` limit, falling back to PyTorch `sigmoid + torch.topk` (`sbtopk::gatherTopK` + `bitonicSortKVInPlace`, measured `61.6..121.2 us/L` = `2.46..4.85 ms` / 40L).
  - **Real `sqrtsoftplus` routing (DSV4.1-Flash)**: `dsv4_topk.py` guards `_dsv4_topk_kernel` behind `if current_platform.is_cuda():` (false on ROCm, `NameError` if called); `vllm_hcu`'s `sqrtsoftplus_routing.py` only whitelists `M=1024` for `(384, 6)` so all Decode buckets `M=6..252` miss LightOp; `_moe_C.topk_softplus_sqrt` is absent on ROCm. Real Decode routing therefore falls back to PyTorch (`66.8..124.4 us/L` = `2.67..4.98 ms` / 40L). Even if LightOp `moe_fused_gate_sqrtsoftplus_v41_hcu` is forced on for `M <= 252`, it takes `17.50..18.50 us/L` (`0.70..0.74 ms` / 40L).
  - **TRA-121 impact on real routing**: Both real `sigmoid` and real `sqrtsoftplus` drop to **`4.11..5.52 us/L` (`0.164..0.221 ms` / 40L)** through `FusedTopKBiasRouter` binding and `patch_fused_topk_bias_router`, with exact fallback preserved for all other shapes (`N != 384`, `K != 6`, hash routing, or opt-out).

---

## Architecture & Prototype Bakeoff

Both parts were benchmarked against hand-written HIP (`hipcc --offload-arch=gfx938`) prototypes on `nmz30` HCU[4] before selecting the final pure-Triton design:

### Part A: Router GEMM Split-K (`router_stagger_triton.py`)

| Prototype (`nmz30` HCU[4], `M=6..64`, 40L Cold-L2) | Latency (`us/L`) | Outcome |
|---|---:|---|
| HIP VALU 384-wave (`proto_gemm.hip`) | `10.22` (`M=6`) | Slower than MFMA/Triton, poor scaling at `M >= 24` |
| HIP MFMA uncoalesced (`proto_gemm_v2.hip`) | `11..19` | Uncoalesced weight loads hurt HBM BW |
| HIP MFMA coalesced-LDS 1K / 2K (`proto_gemm_v3.hip`) | `8.33..14.0` | Competitive only at `M=6`; slower for `M >= 18` |
| **Pure Triton 64-CU Split-K (selected)** | **`8.10..10.46`** | **Fastest across `M=1..252`, zero `hipcc`/`.so` build** |

- **Kernel structure**:
  - Stage 1 (`_router_splitk_stage1_kernel`): Grid `(cdiv(M, BM), 384 // BN, SPLIT_K)` with 5 runtime-`M` tiers (`M<=16`: `BM=16, BN=64, BK=64, SPLIT_K=10` -> 60 CTAs; `M<=32`: `BM=32, BN=64, BK=64, SPLIT_K=10` -> 60 CTAs; `M<=64`: `BM=64, BN=64, BK=64, SPLIT_K=10` -> 60 CTAs; `M<=128`: `BM=64, BN=64, BK=64, SPLIT_K=8` -> 96 CTAs; `M<=256`: `BM=64, BN=64, BK=64, SPLIT_K=4` -> 96 CTAs). Uses `tl.dot(..., input_precision="ieee", out_dtype=tl.float32)` into an FP32 partial workspace.
  - Stage 2 (`_router_splitk_reduce_kernel`): Vectorized FP32 reduction across `SPLIT_K` into contiguous `(M, 384)` FP32 logits.
  - **HIP Graph safety**: Pre-allocates the partial buffer inside the captured call with no cached cross-graph mutable state and no dynamic allocations during replay (verified `delta_alloc == 0` under `torch.cuda.memory_stats()`).

### Part B: 384-Expert Single-Wave `64x6` Top-6 (`fused_topk_bias_384_triton.py`)

| Prototype (`nmz30` HCU[4], `M=6..252`, 40L HIP Graph) | Latency (`us/L`) | Outcome |
|---|---:|---|
| HIP `uint64_t` packed sort6 (`proto_topk384.hip`) | `5.61..6.72` | Multi-cycle `ds_bpermute` shuffles |
| HIP 32-bit `__ballot` (`proto_topk384_v2.hip`) | `5.99..7.02` | Slower than Triton DPP reductions |
| Triton `BLOCK_N=512` padded | `4.39..5.43` | 128 wasted masked lanes per wave |
| Triton `tl.argmax` + post-gather | `5.41..6.62` | Extra gather pass |
| **Pure Triton `64x6` exact wave64 (selected)** | **`4.11..5.52`** | **Zero dead lanes, zero LDS, LLVM 1-cycle AMD DPP** |

- **Kernel structure**:
  - 1 CTA = 1 wave64 (`num_warps=1`, `threads_per_warp=64`, `0` shared memory) per token `m`.
  - Each of the 64 lanes holds exactly 6 experts at stride 64 (`lane + 64 * c`, `c in 0..5`): 6 unmasked coalesced wave64 loads, zero padding, zero wasted lanes.
  - Exact `sqrtsoftplus` uses Kahan's pure-Triton `log1p` identity:
    `z = exp(-|x|); u = 1.0 + z; corr = where(u == 1.0, z, (z * log(u)) / (u - 1.0)); score = sqrt(max(x, 0.0) + corr)`.
    This fixes both `log(1 + exp(-35))` underflow-to-zero and ROCm OCML `libdevice.log1p` odd/even 1-ULP chunk asymmetry discovered during stress testing.
  - Iterative 6-step wave reduction uses exact FP32 max + deterministic lowest-expert-ID tie-breaking (`sel_idx = tl.min(tl.where(sel == max_val, idx, 1024))`), matching CPU stable sort, `dsv4_topk`, and LightOp. NaNs are masked to `-1e30` so non-NaN experts always win.
  - Supports `e_score_correction_bias`, `bias_vl` + `input_ids` + `image_sentinel_lo`, `is_padding`, `renormalize`, `routed_scaling_factor`, and `int32`/`int64` output IDs.

---

## Measured GPU Benchmarks (`nmz30` `HIP_VISIBLE_DEVICES=4`)

All numbers are taken verbatim from [gpu_bench.log](file:///public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/decode-issue-rsi-20261204/workspace/issue/history/development/TRA-121/gpu_bench.log) (40 distinct layer weights = `157.3 MB` >> `8 MB` L2 to force realistic Cold-L2 HBM weight reads; 100 full 40-layer HIP Graph replays = 4000 layer calls; plus 1000-replay 1-layer L2-warm sanity check).

### Part A: Router GEMM `(M, 5120) @ (384, 5120)^T -> FP32` (40L Cold-L2)

| `M` | rocBLAS (`us/L` / `40L ms`) | OldStagger (`us/L` / `40L ms`) | TRA-121 Split-K (`us/L` / `40L ms`) | Speedup vs rocBLAS | Eff. HBM BW |
|---:|---:|---:|---:|---:|---:|
| 1 | 81.56 / 3.263 | 20.21 / 0.808 | **8.10 / 0.324** | 10.07x | 487 GB/s |
| 4 | 81.58 / 3.263 | 20.22 / 0.809 | **8.27 / 0.331** | 9.86x | 481 GB/s |
| 5 | 81.70 / 3.268 | 20.37 / 0.815 | **8.27 / 0.331** | 9.88x | 483 GB/s |
| 6 | 16.76 / 0.671 | 20.37 / 0.815 | **8.48 / 0.339** | 1.98x | 472 GB/s |
| 12 | 17.00 / 0.680 | 20.38 / 0.815 | **8.49 / 0.340** | 2.00x | 480 GB/s |
| 18 | 17.11 / 0.684 | 20.44 / 0.817 | **9.12 / 0.365** | 1.88x | 455 GB/s |
| 24 | 17.19 / 0.688 | 20.41 / 0.816 | **9.25 / 0.370** | 1.86x | 455 GB/s |
| 30 | 81.14 / 3.246 | 20.28 / 0.811 | **9.28 / 0.371** | 8.74x | 462 GB/s |
| 36 | 80.78 / 3.231 | 20.18 / 0.807 | **10.30 / 0.412** | 7.84x | 423 GB/s |
| 42 | 80.62 / 3.225 | 20.23 / 0.809 | **9.85 / 0.394** | 8.19x | 450 GB/s |
| 48 | 80.67 / 3.227 | 20.40 / 0.816 | **10.14 / 0.406** | 7.96x | 444 GB/s |
| 60 | 80.69 / 3.228 | 20.37 / 0.815 | **10.44 / 0.417** | 7.73x | 445 GB/s |
| 64 | 80.70 / 3.228 | 20.37 / 0.815 | **10.46 / 0.418** | 7.72x | 448 GB/s |
| 120 | 43.42 / 1.737 | N/A | **13.64 / 0.546** | 3.18x | 392 GB/s |
| 252 | 82.14 / 3.286 | N/A | **19.35 / 0.774** | 4.25x | 357 GB/s |

Single-layer 1000-replay HIP Graph medians (L2-warm) confirm consistent gains: `M=6` `19.17 -> 9.32 us` (2.06x), `M=30` `59.98 -> 9.86 us` (6.08x), `M=64` `61.24 -> 11.46 us` (5.35x), `M=252` `82.65 -> 20.74 us` (3.99x).

### Part B: 384-Expert Top-6 Routing (40L HIP Graph Replay)

| `M` | PyTorch `sigmoid` (`us/L` / `ms`) | PyTorch `sqrtsp` (`us/L` / `ms`) | `uniform_random` (`us/L` / `ms`) | LightOp `sqrtsp` (`us/L` / `ms`) | TRA-121 `sigmoid` (`us/L` / `ms`) | TRA-121 `sqrtsp` (`us/L` / `ms`) |
|---:|---:|---:|---:|---:|---:|---:|
| 5 | 62.6 / 2.50 | 68.7 / 2.75 | 58.0 / 2.32 | 17.50 / 0.70 | **4.11 / 0.164** | **4.49 / 0.180** |
| 6 | 61.6 / 2.46 | 66.8 / 2.67 | 59.0 / 2.36 | 17.64 / 0.71 | **4.11 / 0.165** | **4.49 / 0.180** |
| 12 | 62.0 / 2.48 | 68.1 / 2.73 | 61.6 / 2.47 | 17.62 / 0.70 | **4.12 / 0.165** | **4.52 / 0.181** |
| 18 | 66.7 / 2.67 | 70.5 / 2.82 | 61.8 / 2.47 | 17.66 / 0.71 | **4.15 / 0.166** | **4.53 / 0.181** |
| 24 | 67.6 / 2.71 | 70.2 / 2.81 | 64.1 / 2.56 | 17.66 / 0.71 | **4.19 / 0.168** | **4.55 / 0.182** |
| 30 | 68.6 / 2.74 | 70.9 / 2.84 | 64.5 / 2.58 | 17.69 / 0.71 | **4.20 / 0.168** | **4.56 / 0.183** |
| 36 | 69.1 / 2.77 | 73.0 / 2.92 | 65.3 / 2.61 | 17.70 / 0.71 | **4.21 / 0.168** | **4.59 / 0.184** |
| 48 | 72.4 / 2.90 | 75.5 / 3.02 | 67.3 / 2.69 | 17.76 / 0.71 | **4.28 / 0.171** | **4.63 / 0.185** |
| 60 | 72.7 / 2.91 | 78.3 / 3.13 | 68.6 / 2.75 | 17.82 / 0.71 | **4.33 / 0.173** | **4.73 / 0.189** |
| 64 | 73.8 / 2.95 | 77.5 / 3.10 | 68.9 / 2.76 | 17.78 / 0.71 | **4.35 / 0.174** | **4.70 / 0.188** |
| 96 | 78.6 / 3.14 | 82.6 / 3.30 | 71.8 / 2.87 | 17.97 / 0.72 | **4.54 / 0.182** | **4.92 / 0.197** |
| 120 | 82.1 / 3.29 | 84.7 / 3.39 | 73.0 / 2.92 | 18.07 / 0.72 | **4.65 / 0.186** | **5.03 / 0.201** |
| 192 | 89.0 / 3.56 | 95.7 / 3.83 | 80.5 / 3.22 | 18.29 / 0.73 | **4.96 / 0.198** | **5.30 / 0.212** |
| 252 | 121.2 / 4.85 | 124.4 / 4.98 | 114.0 / 4.56 | 18.50 / 0.74 | **5.15 / 0.206** | **5.52 / 0.221** |

### Part C: End-to-End Router (`GEMM + sqrtsoftplus Top-6`, 40L Cold-L2)

| `M` | Baseline rocBLAS + PT (`us/L` / `40L ms`) | LightOp `mega_gate` (`us/L` / `40L ms`) | TRA-121 Modular (`us/L` / `40L ms`) | TRA-121 Fused (`us/L` / `40L ms`) | 40L Saved (Fused vs Base) |
|---:|---:|---:|---:|---:|---:|
| 6 | 84.61 / 3.384 | 39.57 / 1.583 | 13.03 / 0.521 | **11.27 / 0.451** | **-2.934 ms** (7.5x) |
| 12 | 88.89 / 3.556 | 43.18 / 1.727 | 13.07 / 0.523 | **11.34 / 0.454** | **-3.102 ms** (7.8x) |
| 18 | 90.44 / 3.618 | 43.46 / 1.738 | 13.64 / 0.546 | **11.77 / 0.471** | **-3.147 ms** (7.7x) |
| 24 | 92.13 / 3.685 | 43.79 / 1.752 | 13.09 / 0.524 | **11.48 / 0.459** | **-3.226 ms** (8.0x) |
| 30 | 156.14 / 6.246 | 44.54 / 1.782 | 13.20 / 0.528 | **11.56 / 0.463** | **-5.783 ms** (13.5x) |
| 36 | 155.93 / 6.237 | 43.49 / 1.740 | 14.19 / 0.568 | **12.72 / 0.509** | **-5.729 ms** (12.3x) |
| 48 | 157.63 / 6.305 | 44.86 / 1.795 | 14.22 / 0.569 | **12.75 / 0.510** | **-5.795 ms** (12.4x) |
| 60 | 160.74 / 6.429 | 44.44 / 1.778 | 14.35 / 0.574 | **12.80 / 0.512** | **-5.917 ms** (12.6x) |
| 64 | 161.47 / 6.459 | 44.88 / 1.795 | 14.37 / 0.575 | **12.84 / 0.513** | **-5.945 ms** (12.6x) |
| 120 | 130.14 / 5.206 | 65.16 / 2.607 | 17.79 / 0.712 | **15.50 / 0.620** | **-4.585 ms** (8.4x) |
| 252 | 223.99 / 8.960 | 114.72 / 4.589 | 23.90 / 0.956 | **21.44 / 0.857** | **-8.102 ms** (10.5x) |

---

## Verification & Contract Tests

1. **Full TRA-121 Suite (`test_tra121.py` -> `gpu_bench.log`)**:
   - Part A L1 parity: All 19 `M` buckets (`0, 1, 2, 3, 4, 5, 6, 12, 18, 24, 30, 36, 42, 48, 60, 64, 120, 192, 252`) x 4 amplitudes (`0.01, 0.5, 2.0, 8.0`): `max_abs_err(amp=2.0) = 2.86e-06 <= rocBLAS 1.29e-05`, zero NaNs, bitwise deterministic, zero GPU allocations during HIP Graph replay.
   - Part B L1 parity: All 23 buckets (`M=0, 1, 5, 6..252`) x (`sigmoid`, `sqrtsoftplus`) x (`int32`, `int64`) + tie-breaking (all-zero, `-0.0/+0.0`, equal chunks across stride-64 lanes), extreme values (`-35, -40, +35, +40`), NaN inputs, `is_padding`, `bias_vl` + image sentinels, `bias=None`, `renormalize=False`: **EXACT `topk_ids` match**, `max_w_err <= 8.94e-08`, zero replay allocations.
   - Part C Fused parity: Bitwise identical (`0.0` diff) to sequential Split-K + Top-6 across 13 buckets (`M=0..252`) for both `sigmoid` and `sqrtsoftplus`.
   - Adapter wiring: Verified `GateLinear` binding (`bind_router`), `FusedTopKBiasRouter` binding (`bind_topk_router` for `sigmoid` and `sqrtsoftplus`), `RoutingSimulatorRouter` untouched isolation, and `patch_fused_topk_bias_router` dispatch plus fallback (`N=256`, `HCU_VLLM_TOPK_384_K6=0`).
2. **Existing Contract Pytests**:
   - `adapter-das/tests/kernels/test_router_stagger.py`, `vllm-hcu/tests/vllm033/test_router_fusion_policy.py`, `vllm-hcu/tests/vllm033/gfx938/test_router_stagger_contract_hcu.py`: **37/37 passed**.
   - `vllm-hcu/tests/runtime_patch/test_lightop_sqrtsoftplus_routing.py`: **21/21 passed**.

---

## Deliverables & Patch Verification

All deliverables live under `workspace/issue/history/development/TRA-121/`:

- [`adapter-das.patch`](file:///public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/decode-issue-rsi-20261204/workspace/issue/history/development/TRA-121/adapter-das.patch) (base `bc0e00d`, `git apply --check` clean against clean main repo):
  - `hcu_adapter/kernels/router_stagger_triton.py` (64-CU Split-K Router GEMM covering `0 <= M <= 256` + `project_splitk_partials`)
  - `hcu_adapter/kernels/fused_topk_bias_384_triton.py` (new single-wave `64x6` Top-6 kernel + fused 2-kernel `fused_router_gemm_topk_384_k6`)
  - `tests/kernels/test_router_stagger.py` (updated Split-K contract tests covering `M=0..252` and HIP Graph replay)
- [`vllm-hcu.patch`](file:///public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/decode-issue-rsi-20261204/workspace/issue/history/development/TRA-121/vllm-hcu.patch) (base `a4e56b4`, `git apply --check` clean against clean main repo):
  - `adapter_extension/src/hcu_vllm_das/moe/router_stagger.py` (adds `bind_topk_router` and `topk_384_k6_enabled` alongside `bind_router`; preserves all `GateLinear` contracts and `RoutingSimulatorRouter` isolation)
  - `adapter_extension/src/hcu_vllm_das/models/v41_pcp.py` (wires `bind_router(cfg, self.ffn)` into non-PCP `HcuV41Fp4EplbDecoderLayer.__init__`)
  - `vllm_hcu/patch/worker/op_opt/moe/patch_fused_topk_bias_router.py` (adds opt-out wrapper on `fused_topk_bias` routing `(N=384, K=6, sigmoid|sqrtsoftplus, hash_indices_table=None)` to `fused_topk_bias_384_k6`; preserves `vllm_topk_softplus_sqrt` wrapper identically)
- [`test_tra121.py`](file:///public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/decode-issue-rsi-20261204/workspace/issue/history/development/TRA-121/test_tra121.py)
- [`gpu_bench.log`](file:///public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/decode-issue-rsi-20261204/workspace/issue/history/development/TRA-121/gpu_bench.log)
- [`SUMMARY.md`](file:///public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/decode-issue-rsi-20261204/workspace/issue/history/development/TRA-121/SUMMARY.md)

### Runtime Switches & Reproduction

- **Runtime opt-out**: `VLLM_HCU_USE_CUSTOM_OPS=0` disables both Router GEMM and Top-6; `HCU_VLLM_TOPK_384_K6=0` disables only the 384-expert Top-6 fast path.
- **Single-GPU Reproduction (`nmz30` `HIP_VISIBLE_DEVICES=4`)**:
```bash
ssh nmz30 'docker exec -e HIP_VISIBLE_DEVICES=4 vllm_033_1126_laibao bash -c "
  LANE=/public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/decode-issue-rsi-20261204/workspace/issue/history/development/_lanes/TRA-121
  OUT=/public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/decode-issue-rsi-20261204/workspace/issue/history/development/TRA-121
  export PYTHONPATH=\$LANE/adapter-das:\$LANE/vllm-hcu:\$LANE/vllm-hcu/adapter_extension/src:\$PYTHONPATH
  python3 \$OUT/test_tra121.py
"'
```
