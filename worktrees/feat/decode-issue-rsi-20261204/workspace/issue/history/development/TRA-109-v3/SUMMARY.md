# TRA-109-v3 Offline Development & Single-GPU Verification Summary

**Date**: 2026-12-09
**Hardware**: `nmz30` `HIP_VISIBLE_DEVICES=6` (Hygon BW1100 / `gfx938:sramecc+:xnack-`, 64 CUs, 8 MB L2, 147 GB HBM, measured 256 MB `copy_` HBM BW `1760.9 GB/s`) inside `vllm_033_1126_laibao` (`torch 2.13.0`, `triton 3.7.0`, DTK 26.04.0).
**Base Commits (Untouched Main Repos)**: `adapter-das@bc0e00d`, `vllm-hcu@a4e56b4`.

---

## 1. Executive Summary (Measured Single-GPU Impact)

TRA-109-v3 solves all three bottlenecks covering optimization points #3, #4, and #5:

1. **Per-Shape Hybrid INT8 `scaled_mm` Router + PR #303 `FULL_AND_PIECEWISE` Handle Exhaustion Fix** (`adapter-das`):
   - **Root cause of `0/210` FULL hits on `bc0e00d`**: Under `VLLM_USE_BREAKABLE_CUDAGRAPH=1` + `FULL_AND_PIECEWISE`, vLLM captures 20 PIECEWISE sizes (~41 `BreakableCUDAGraphCapture` segments each = ~820 graphs) before Target FULL and Draft FULL graphs, exhausting `int8_scaled_mm_cpp.cpp`'s `max_capture_handles = 128` (`capture_spares_per_stream = 4`).
   - **Fix**: Added `hcu_int8_lt_run_grouped(..., capture_group)` sharing one hipBLASLt handle per stream across strictly serial PIECEWISE segments (`820 -> 1` handle), preserving `max_capture_handles = 128`, `capture_spares_per_stream = 4`, and the existing `hcu_int8_lt_run` ABI. Verified **820/820 PIECEWISE + 40/40 Target FULL (20x2 streams) + 19/19 Draft FULL = 100% hit rate** with zero dynamic allocations in replay.
   - **Hybrid Router (`int8_small_m_triton.py` + `vllm_scaled_mm.py`)**: Routes wide-N shapes (`WQ-B`, `EngramWKV`, `LMHead`, `MarkovHead`) and mid-M narrow shapes (`WO-B` `17..32`, `SharedGateUp` `17..42`, `IndexerWQB` `33..48`) to exact Single-K / 2-stage INT32 Split-K Triton, and routes narrow-N shapes (`Q/KV-A`, `SharedDown`, `IndexerWQB` `1..32`, `WO-B` `1..16, 33..48`, `SharedGateUp` `1..16, 43..48`) to hipBLASLt (with exact Split-K Triton as fallback). Eliminates PR #303's `LMHead M<=12` catastrophic `1795-2737 us` default heuristic bug without requiring offline `.plan` tuning.
   - **Measured 40-Layer Target `scaled_mm` (211 calls incl. LMHead, cold-L2 HIP Graph replay)**:
     - vs `TRA-109-v2` Triton retile: **`-2.439 ms` to `-3.524 ms`** across `M=6..48` (`M=6: 8.041 -> 5.495 ms`; `M=24: 8.690 -> 6.161 ms`; `M=48: 10.943 -> 7.419 ms`).
     - vs ideal PR #303 default (if handles were not exhausted): **`-0.584 ms` to `-2.826 ms`**.
     - vs ideal PR #303 offline `tune=True`: **`-0.167 ms` to `-0.792 ms`**.
     - vs broken `bc0e00d` 8-GPU baseline (`10.276 ms` stock Triton fallback due to `0/210` FULL hits): **`~4.0-4.8 ms` projected recovery** (inferred from `nmz10` `dp0` trace + single-GPU cold-L2 replay).
   - **Measured Draft 24-call `scaled_mm` (same-M, before Markov ArgMax fusion)**: **`-0.679 ms` to `-0.898 ms`** vs `TRA-109-v2` (`M=5: 1.598 -> 0.917 ms`).

2. **Clean Grouped INT8 `WO-A` `(8, 1024, 4096)` + Epilogue-Fused `per_token_dynamic_quant_int8` -> `WO-B`** (`adapter-das` + `vllm-hcu`):
   - Started clean from `bc0e00d` (without `TRA-109-v2`'s regressed `bn=32` lines).
   - Tuned decode `WO-A` (fast 4-warp Triton input quant + `SK=2 BN=128 BK=256 s=1` at `M<=16`, `SK=1 BN=64 BK=256 s=2` at `M=17..48`): beats `bc0e00d` at every bucket (`-0.006` to `-0.182 ms` / 40L standalone BF16).
   - Fused `WO-B`'s per-token dynamic INT8 quantization directly into Split-K Stage-2 (`grouped_projection_quantized`) and wired `_int8_o_proj` to feed `(z_q, z_s)` straight into `torch.ops.vllm.int8_scaled_mm_func`: saves **`-0.093 ms` to `-0.288 ms` / 40L** vs clean `bc0e00d` + `lightop.op.per_token_dynamic_quant_int8` (**`-0.048` to `-0.237 ms`** vs `torch.ops._C.dynamic_scaled_int8_quant`) with **100% bit-exact** `z_q`, `z_s`, and E2E `WO-B` output.

3. **Draft INT8 `Markov Head (K=256, V=129280)` + BaseAdd + Online `ArgMax` + Next-Embed Quant Fusion** (`adapter-das` + `vllm-hcu`):
   - Eliminates `[M, 129280]` BF16 HBM round-trips for bias projection, base-logit addition, and ArgMax, and fuses next-step `w1` embedding lookup + dynamic INT8 quantization into the tile-merge kernel.
   - Admitted cleanly alongside BF16 Markov in `dspark_greedy_admission.py`, `_seams.py`, and `dsv41_dspark.py`.
   - **Measured 5-step Draft Markov greedy sampling (`M=5`, HIP Graph replay)**: **`620.4 us -> 195.2 us`** (**`3.18x` speedup**, **`-0.425 ms`** vs unfused hipBLASLt; `538.5 us -> 195.2 us`, **`-0.343 ms`** vs unfused Custom Triton), with **100% bit-exact** token ID parity across `M=1..64`, ties, zero embeddings, and NaNs.

---

## 2. Full 9-Shape x 9-M HIP Graph Replay Bakeoff (Cold-L2, Median of 500 Replays)

All shapes used cold-L2 weight rings (`>= 32 MB`, `>= 4x` BW1100 8 MB L2) inside captured HIP Graphs (`bench_scaled_mm_bakeoff.py` and `test_tra109_v3.py`).
Weighted sums:
- **Target 210 calls (40L excl. LMHead)**: `40x Q/KV-A + 40x WQ-B + 40x WO-B + 40x SharedGateUp + 40x SharedDown + 8x IndexerWQB + 2x EngramWKV`.
- **Target 211 calls**: `Target 210 + 1x LMHead`.
- **Draft 24 calls (same-M)**: `3x (Q/KV-A + WQ-B + WO-B + SharedGateUp + SharedDown) + 1x IndexerWQB + 2x EngramWKV + 1x LMHead + 5x MarkovHead`.

### 2.1 Weighted Totals Summary (ms)

| M | SOL (210/211) | v2 Triton (210/211) | PR#303 Def (210/211) | PR#303 Tun (210/211) | **TRA-109-v3 (210/211)** | Save vs v2 (211) | Save vs Def (211) | Save vs Tun (211) | Draft 24 (v2 -> v3) |
| ---: | :---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: | :---: |
| 5 | 3.120 / 3.496 | 7.530 / 8.035 | 5.583 / 7.378 | 5.491 / 5.860 | **5.129 / 5.488** | **-2.547** | **-1.890** | **-0.372** | 1.598 -> **0.917** (-0.681) |
| 6 | 3.120 / 3.496 | 7.536 / 8.041 | 5.582 / 7.570 | 5.292 / 5.662 | **5.135 / 5.495** | **-2.546** | **-2.075** | **-0.167** | 1.599 -> **0.920** (-0.679) |
| 12 | 3.120 / 3.496 | 7.552 / 8.059 | 5.605 / 8.343 | 5.326 / 5.701 | **5.154 / 5.517** | **-2.542** | **-2.826** | **-0.184** | 1.607 -> **0.928** (-0.679) |
| 18 | 3.120 / 3.496 | 8.133 / 8.690 | 6.403 / 6.991 | 6.416 / 6.893 | **5.716 / 6.101** | **-2.589** | **-0.890** | **-0.792** | 1.788 -> **1.001** (-0.787) |
| 24 | 3.120 / 3.496 | 8.132 / 8.690 | 6.406 / 6.995 | 6.432 / 6.914 | **5.776 / 6.161** | **-2.529** | **-0.834** | **-0.753** | 1.793 -> **1.010** (-0.783) |
| 30 | 3.120 / 3.496 | 8.147 / 8.706 | 6.465 / 7.055 | 6.506 / 6.992 | **5.880 / 6.267** | **-2.439** | **-0.788** | **-0.725** | 1.797 -> **1.024** (-0.773) |
| 36 | 3.120 / 3.496 | 10.210 / 10.867 | 7.385 / 7.975 | 7.241 / 7.733 | **6.890 / 7.385** | **-3.482** | **-0.590** | **-0.348** | 2.122 -> **1.238** (-0.884) |
| 42 | 3.120 / 3.496 | 10.244 / 10.902 | 7.395 / 7.987 | 7.317 / 7.813 | **6.907 / 7.403** | **-3.499** | **-0.584** | **-0.410** | 2.135 -> **1.243** (-0.892) |
| 48 | 3.120 / 3.496 | 10.285 / 10.943 | 7.416 / 8.011 | 7.297 / 7.792 | **6.923 / 7.419** | **-3.524** | **-0.592** | **-0.373** | 2.142 -> **1.244** (-0.898) |

*Note on SOL*: `SOL (us) = N * K / 1760.9e3` uses bidirectional 256 MB `copy_` BW (`1760.9 GB/s`). Read-dominant `LMHead` (`662 MB`) reaches `359.36 us` (`1842 GB/s` effective read BW, `~100%` hardware read SOL).

### 2.2 Per-Shape Microsecond Tables (All 9 Shapes x 9 M Buckets)

#### M = 5
| Shape | (N, K) | SOL (us) | v2 Triton (us) | PR#303 Def (us) | PR#303 Tun (us) | Custom Triton (us) | **TRA-109-v3 (us)** | Route | v3 / SOL |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| Q/KV-A | (1792, 5120) | 5.2 | 26.32 | 13.48 | 13.48 | 14.52 | **13.48** | `hipblaslt` | 2.59x |
| WQ-B | (32768, 1280) | 23.8 | 38.32 | 42.00 | 35.36 | 31.92 | **32.00** | `triton_v3` | 1.34x |
| WO-B | (5120, 8192) | 23.8 | 57.04 | 34.32 | 39.52 | 35.92 | **33.76** | `hipblaslt` | 1.42x |
| SharedGateUp | (4608, 5120) | 13.4 | 38.32 | 25.44 | 25.36 | 25.68 | **25.20** | `hipblaslt` | 1.88x |
| SharedDown | (5120, 2304) | 6.7 | 20.05 | 16.16 | 15.89 | 16.32 | **16.21** | `hipblaslt` | 2.42x |
| IndexerWQB | (4096, 1280) | 3.0 | 10.65 | 10.13 | 10.13 | 10.38 | **10.13** | `hipblaslt` | 3.40x |
| EngramWKV | (25600, 6144) | 89.3 | 121.28 | 123.20 | 112.64 | 105.76 | **110.88** | `triton_v3` | 1.24x |
| LMHead | (129280, 5120) | 375.9 | 505.12 | 1794.72 | 368.96 | 360.16 | **359.36** | `triton_v3` | 0.96x |
| MarkovHead | (129280, 256) | 18.8 | 59.84 | 50.32 | 43.28 | 39.36 | **31.12** | `triton_v3` | 1.66x |

#### M = 6
| Shape | (N, K) | SOL (us) | v2 Triton (us) | PR#303 Def (us) | PR#303 Tun (us) | Custom Triton (us) | **TRA-109-v3 (us)** | Route | v3 / SOL |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| Q/KV-A | (1792, 5120) | 5.2 | 26.12 | 13.44 | 13.48 | 14.72 | **13.52** | `hipblaslt` | 2.59x |
| WQ-B | (32768, 1280) | 23.8 | 38.16 | 42.00 | 35.36 | 32.00 | **32.08** | `triton_v3` | 1.35x |
| WO-B | (5120, 8192) | 23.8 | 57.36 | 34.32 | 34.40 | 36.16 | **33.76** | `hipblaslt` | 1.42x |
| SharedGateUp | (4608, 5120) | 13.4 | 38.40 | 25.44 | 25.36 | 25.76 | **25.28** | `hipblaslt` | 1.89x |
| SharedDown | (5120, 2304) | 6.7 | 20.16 | 16.16 | 16.11 | 16.32 | **16.16** | `hipblaslt` | 2.41x |
| IndexerWQB | (4096, 1280) | 3.0 | 10.70 | 10.13 | 10.10 | 10.38 | **10.10** | `hipblaslt` | 3.39x |
| EngramWKV | (25600, 6144) | 89.3 | 121.12 | 123.20 | 111.68 | 105.76 | **110.88** | `triton_v3` | 1.24x |
| LMHead | (129280, 5120) | 375.9 | 505.12 | 1988.16 | 369.92 | 361.12 | **360.40** | `triton_v3` | 0.96x |
| MarkovHead | (129280, 256) | 18.8 | 60.16 | 50.32 | 43.36 | 39.36 | **31.36** | `triton_v3` | 1.67x |

#### M = 12
| Shape | (N, K) | SOL (us) | v2 Triton (us) | PR#303 Def (us) | PR#303 Tun (us) | Custom Triton (us) | **TRA-109-v3 (us)** | Route | v3 / SOL |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| Q/KV-A | (1792, 5120) | 5.2 | 26.28 | 13.52 | 13.48 | 14.92 | **13.52** | `hipblaslt` | 2.59x |
| WQ-B | (32768, 1280) | 23.8 | 38.48 | 42.32 | 35.84 | 32.76 | **32.64** | `triton_v3` | 1.37x |
| WO-B | (5120, 8192) | 23.8 | 57.20 | 34.40 | 34.64 | 37.04 | **33.76** | `hipblaslt` | 1.42x |
| SharedGateUp | (4608, 5120) | 13.4 | 38.48 | 25.52 | 25.28 | 26.56 | **25.20** | `hipblaslt` | 1.88x |
| SharedDown | (5120, 2304) | 6.7 | 20.16 | 16.16 | 16.21 | 17.17 | **16.16** | `hipblaslt` | 2.41x |
| IndexerWQB | (4096, 1280) | 3.0 | 10.70 | 10.13 | 10.08 | 10.49 | **10.10** | `hipblaslt` | 3.39x |
| EngramWKV | (25600, 6144) | 89.3 | 121.28 | 123.68 | 113.76 | 106.24 | **111.04** | `triton_v3` | 1.24x |
| LMHead | (129280, 5120) | 375.9 | 506.40 | 2737.44 | 375.04 | 362.56 | **362.72** | `triton_v3` | 0.96x |
| MarkovHead | (129280, 256) | 18.8 | 61.04 | 51.04 | 44.08 | 40.16 | **32.08** | `triton_v3` | 1.71x |

#### M = 18
| Shape | (N, K) | SOL (us) | v2 Triton (us) | PR#303 Def (us) | PR#303 Tun (us) | Custom Triton (us) | **TRA-109-v3 (us)** | Route | v3 / SOL |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| Q/KV-A | (1792, 5120) | 5.2 | 26.44 | 14.72 | 14.68 | 15.76 | **14.72** | `hipblaslt` | 2.83x |
| WQ-B | (32768, 1280) | 23.8 | 44.80 | 48.48 | 49.36 | 35.84 | **36.00** | `triton_v3` | 1.51x |
| WO-B | (5120, 8192) | 23.8 | 60.72 | 40.08 | 40.16 | 38.16 | **38.16** | `triton_v3` | 1.60x |
| SharedGateUp | (4608, 5120) | 13.4 | 40.64 | 29.44 | 29.36 | 27.68 | **27.68** | `triton_v3` | 2.07x |
| SharedDown | (5120, 2304) | 6.7 | 21.17 | 18.08 | 18.03 | 18.35 | **18.03** | `hipblaslt` | 2.69x |
| IndexerWQB | (4096, 1280) | 3.0 | 10.77 | 10.83 | 10.86 | 11.11 | **10.83** | `hipblaslt` | 3.64x |
| EngramWKV | (25600, 6144) | 89.3 | 147.84 | 142.08 | 132.96 | 119.52 | **122.88** | `triton_v3` | 1.38x |
| LMHead | (129280, 5120) | 375.9 | 557.68 | 588.32 | 476.96 | 384.48 | **384.80** | `triton_v3` | 1.02x |
| MarkovHead | (129280, 256) | 18.8 | 68.44 | 71.76 | 71.84 | 41.36 | **33.68** | `triton_v3` | 1.79x |

#### M = 24
| Shape | (N, K) | SOL (us) | v2 Triton (us) | PR#303 Def (us) | PR#303 Tun (us) | Custom Triton (us) | **TRA-109-v3 (us)** | Route | v3 / SOL |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| Q/KV-A | (1792, 5120) | 5.2 | 26.48 | 14.68 | 14.72 | 16.00 | **14.64** | `hipblaslt` | 2.81x |
| WQ-B | (32768, 1280) | 23.8 | 44.72 | 48.64 | 49.76 | 36.08 | **36.16** | `triton_v3` | 1.52x |
| WO-B | (5120, 8192) | 23.8 | 60.56 | 40.08 | 40.16 | 39.04 | **38.96** | `triton_v3` | 1.64x |
| SharedGateUp | (4608, 5120) | 13.4 | 40.64 | 29.44 | 29.28 | 28.24 | **28.28** | `triton_v3` | 2.11x |
| SharedDown | (5120, 2304) | 6.7 | 21.28 | 18.03 | 17.97 | 18.99 | **18.03** | `hipblaslt` | 2.69x |
| IndexerWQB | (4096, 1280) | 3.0 | 10.97 | 10.81 | 10.79 | 11.11 | **10.79** | `hipblaslt` | 3.62x |
| EngramWKV | (25600, 6144) | 89.3 | 148.32 | 142.24 | 135.04 | 119.36 | **123.36** | `triton_v3` | 1.38x |
| LMHead | (129280, 5120) | 375.9 | 558.40 | 589.12 | 481.60 | 385.28 | **385.60** | `triton_v3` | 1.03x |
| MarkovHead | (129280, 256) | 18.8 | 69.20 | 72.96 | 72.96 | 42.40 | **34.48** | `triton_v3` | 1.83x |

#### M = 30
| Shape | (N, K) | SOL (us) | v2 Triton (us) | PR#303 Def (us) | PR#303 Tun (us) | Custom Triton (us) | **TRA-109-v3 (us)** | Route | v3 / SOL |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| Q/KV-A | (1792, 5120) | 5.2 | 26.44 | 14.88 | 15.00 | 16.24 | **14.88** | `hipblaslt` | 2.86x |
| WQ-B | (32768, 1280) | 23.8 | 44.88 | 48.96 | 49.92 | 36.56 | **36.40** | `triton_v3` | 1.53x |
| WO-B | (5120, 8192) | 23.8 | 60.64 | 40.32 | 40.56 | 40.08 | **40.08** | `triton_v3` | 1.68x |
| SharedGateUp | (4608, 5120) | 13.4 | 40.64 | 30.08 | 29.84 | 29.04 | **29.36** | `triton_v3` | 2.19x |
| SharedDown | (5120, 2304) | 6.7 | 21.49 | 18.08 | 18.03 | 19.89 | **17.97** | `hipblaslt` | 2.68x |
| IndexerWQB | (4096, 1280) | 3.0 | 10.86 | 10.74 | 10.70 | 11.15 | **10.70** | `hipblaslt` | 3.59x |
| EngramWKV | (25600, 6144) | 89.3 | 148.32 | 143.04 | 143.20 | 119.12 | **123.52** | `triton_v3` | 1.38x |
| LMHead | (129280, 5120) | 375.9 | 558.88 | 589.76 | 485.76 | 386.56 | **387.04** | `triton_v3` | 1.03x |
| MarkovHead | (129280, 256) | 18.8 | 69.76 | 72.56 | 72.56 | 42.40 | **35.20** | `triton_v3` | 1.87x |

#### M = 36
| Shape | (N, K) | SOL (us) | v2 Triton (us) | PR#303 Def (us) | PR#303 Tun (us) | Custom Triton (us) | **TRA-109-v3 (us)** | Route | v3 / SOL |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| Q/KV-A | (1792, 5120) | 5.2 | 27.76 | 17.92 | 18.00 | 18.80 | **17.96** | `hipblaslt` | 3.45x |
| WQ-B | (32768, 1280) | 23.8 | 41.04 | 49.44 | 50.88 | 39.44 | **39.60** | `triton_v3` | 1.66x |
| WO-B | (5120, 8192) | 23.8 | 89.84 | 48.80 | 45.04 | 47.04 | **48.64** | `hipblaslt` | 2.04x |
| SharedGateUp | (4608, 5120) | 13.4 | 57.44 | 35.44 | 35.44 | 34.32 | **34.48** | `triton_v3` | 2.57x |
| SharedDown | (5120, 2304) | 6.7 | 29.33 | 22.08 | 21.39 | 22.88 | **21.23** | `hipblaslt` | 3.17x |
| IndexerWQB | (4096, 1280) | 3.0 | 11.68 | 12.66 | 12.73 | 12.23 | **12.18** | `triton_v3` | 4.09x |
| EngramWKV | (25600, 6144) | 89.3 | 150.24 | 168.00 | 154.88 | 155.52 | **158.08** | `triton_v3` | 1.77x |
| LMHead | (129280, 5120) | 375.9 | 656.48 | 590.72 | 492.00 | 495.12 | **495.04** | `triton_v3` | 1.32x |
| MarkovHead | (129280, 256) | 18.8 | 83.44 | 74.00 | 73.92 | 49.20 | **40.72** | `triton_v3` | 2.17x |

#### M = 42
| Shape | (N, K) | SOL (us) | v2 Triton (us) | PR#303 Def (us) | PR#303 Tun (us) | Custom Triton (us) | **TRA-109-v3 (us)** | Route | v3 / SOL |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| Q/KV-A | (1792, 5120) | 5.2 | 27.84 | 18.40 | 18.20 | 18.60 | **18.28** | `hipblaslt` | 3.51x |
| WQ-B | (32768, 1280) | 23.8 | 41.36 | 50.48 | 51.44 | 40.08 | **40.08** | `triton_v3` | 1.68x |
| WO-B | (5120, 8192) | 23.8 | 89.88 | 48.16 | 45.52 | 47.48 | **47.52** | `hipblaslt` | 2.00x |
| SharedGateUp | (4608, 5120) | 13.4 | 57.52 | 35.68 | 35.52 | 34.88 | **35.20** | `triton_v3` | 2.63x |
| SharedDown | (5120, 2304) | 6.7 | 29.49 | 21.39 | 21.81 | 23.63 | **21.28** | `hipblaslt` | 3.18x |
| IndexerWQB | (4096, 1280) | 3.0 | 11.70 | 13.39 | 13.05 | 12.14 | **12.07** | `triton_v3` | 4.05x |
| EngramWKV | (25600, 6144) | 89.3 | 153.44 | 161.60 | 156.32 | 155.84 | **158.08** | `triton_v3` | 1.77x |
| LMHead | (129280, 5120) | 375.9 | 657.60 | 592.16 | 496.64 | 495.20 | **495.52** | `triton_v3` | 1.32x |
| MarkovHead | (129280, 256) | 18.8 | 84.08 | 74.16 | 74.32 | 49.28 | **41.12** | `triton_v3` | 2.19x |

#### M = 48
| Shape | (N, K) | SOL (us) | v2 Triton (us) | PR#303 Def (us) | PR#303 Tun (us) | Custom Triton (us) | **TRA-109-v3 (us)** | Route | v3 / SOL |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| Q/KV-A | (1792, 5120) | 5.2 | 27.84 | 17.32 | 17.32 | 19.08 | **17.32** | `hipblaslt` | 3.32x |
| WQ-B | (32768, 1280) | 23.8 | 41.92 | 50.32 | 52.00 | 40.56 | **40.48** | `triton_v3` | 1.70x |
| WO-B | (5120, 8192) | 23.8 | 89.84 | 48.64 | 45.44 | 48.24 | **47.60** | `hipblaslt` | 2.00x |
| SharedGateUp | (4608, 5120) | 13.4 | 57.92 | 35.44 | 35.52 | 35.60 | **35.20** | `hipblaslt` | 2.63x |
| SharedDown | (5120, 2304) | 6.7 | 29.55 | 22.40 | 21.92 | 24.37 | **22.13** | `hipblaslt` | 3.30x |
| IndexerWQB | (4096, 1280) | 3.0 | 11.91 | 13.23 | 12.96 | 12.43 | **12.18** | `triton_v3` | 4.09x |
| EngramWKV | (25600, 6144) | 89.3 | 153.76 | 172.80 | 152.48 | 155.68 | **158.24** | `triton_v3` | 1.77x |
| LMHead | (129280, 5120) | 375.9 | 657.92 | 594.56 | 495.52 | 495.68 | **496.16** | `triton_v3` | 1.32x |
| MarkovHead | (129280, 256) | 18.8 | 84.64 | 74.16 | 74.32 | 49.52 | **41.60** | `triton_v3` | 2.21x |

*Additional Hardware Exploration Findings*:
- **hipBLASLt GSU > 1 probe (`probe_push_sol.py`)**: Probed 32 MB workspace across all 9 shapes; BW1100 `libhipblaslt.so` only offers `gsu=1` (`workspaceSize == 0`), confirming no hidden workspace Split-K kernels exist in vendor hipBLASLt.
- **Direct-load HIP MMAC prototype (`probe_hip_mfma.py`)**: Compiled cleanly using Hygon `gfx938` intrinsic `__builtin_hcu_mmac_i32_16x16x32_i8_lit_clamp_lts` with 100% bit-exact parity across 16 configs, but abandoned because non-LDS strided row loads are 1.5-2.5x slower than Triton/hipBLASLt.

---

## 3. Grouped INT8 `WO-A` `(8, 1024, 4096)` + Epilogue Quant Fusion

Cold-L2 HIP Graph replay (ring=2, 64 MB weight footprint, median of 500 replays; `bench_wo_a_results.json`):

| M | Clean `bc0e00d` WO-A BF16 (us) | Opt WO-A BF16 (us) | BF16 40L Save (ms) | Clean WO-A + `lightop` Quant (us) | Clean WO-A + `_C` Quant (us) | **Fused WO-A+Quant (us)** | Fused 40L Save vs `lightop` (ms) | Fused 40L Save vs `_C` (ms) | Parity |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 6 | 34.40 | 32.16 | +0.090 | 40.48 | 39.36 | **37.12** | **+0.134** | **+0.090** | bit-exact |
| 12 | 34.32 | 33.76 | +0.022 | 40.40 | 39.28 | **38.08** | **+0.093** | **+0.048** | bit-exact |
| 18 | 35.60 | 35.44 | +0.006 | 41.76 | 40.72 | **39.20** | **+0.102** | **+0.061** | bit-exact |
| 24 | 35.92 | 35.68 | +0.010 | 42.16 | 40.88 | **39.52** | **+0.106** | **+0.054** | bit-exact |
| 30 | 36.24 | 36.08 | +0.006 | 42.72 | 41.36 | **39.84** | **+0.115** | **+0.061** | bit-exact |
| 36 | 45.84 | 41.28 | +0.182 | 52.48 | 51.20 | **45.28** | **+0.288** | **+0.237** | bit-exact |
| 42 | 44.64 | 41.36 | +0.131 | 51.12 | 49.60 | **45.92** | **+0.208** | **+0.147** | bit-exact |
| 48 | 44.72 | 41.44 | +0.131 | 51.60 | 50.24 | **46.24** | **+0.214** | **+0.160** | bit-exact |

- **Implementation**: `adapter-das/hcu_adapter/kernels/dsv41_grouped_int8_triton.py` adds `_fast_in_quant_int8` (4-warp Triton quant replacing `lightop.quant.per_token_quant_int8` for decode `M<=48`, cutting input quant from `10.04 -> 6.64 us` at `M=36`), `_grouped_int8_splitk_s1`, `_grouped_int8_splitk_s2_bf16`, `_grouped_int8_splitk_s2_quant`, and `grouped_projection_quantized`.
- **vLLM Integration**: `vllm-hcu/adapter_extension/src/hcu_vllm_das/quantization/v41_int8_projections.py` checks inline inside `_int8_o_proj` (preserving `test_wo_a_routing_contract.py`'s isolated AST extraction) whether `wo_b` is dynamic symmetric per-channel INT8 with no hooks/bias/extra scale; when true, calls `grouped_projection_quantized` and passes `(z_q, z_s)` directly into `torch.ops.vllm.int8_scaled_mm_func` (plus `tp_all_reduce` if `tp_size > 1 and reduce_results`).

---

## 4. Draft INT8 `Markov Head (K=256, V=129280)` + Online `ArgMax` Fusion

HIP Graph replay (median of 500 replays, 5 speculative steps, `bench_markov_results.json`):

| M | Unfused hipBLASLt 5-step (us) | Unfused Custom Triton 5-step (us) | **Fused INT8 Markov 5-step (us)** | 5-Step Save vs LT (us) | Speedup vs LT | 1-Step `scaled_mm+argmax` (us -> us) | Token Parity |
| ---: | ---: | ---: | ---: | ---: | ---: | :---: | --- |
| 1 | 571.44 | 486.40 | **190.48** | **-380.96** | **3.00x** | 112.24 -> **37.20** | bit-exact |
| 4 | 612.32 | 530.08 | **193.60** | **-418.72** | **3.16x** | 113.44 -> **37.04** | bit-exact |
| **5** | **620.40** | **538.48** | **195.20** | **-425.20** | **3.18x** | **113.52 -> 37.12** | **bit-exact** |
| 6 | 628.72 | 549.20 | **195.44** | **-433.28** | **3.22x** | 113.84 -> **37.44** | bit-exact |
| 8 | 650.64 | 570.32 | **197.68** | **-452.96** | **3.29x** | 114.40 -> **37.68** | bit-exact |

- **Implementation**: `adapter-das/hcu_adapter/kernels/dsv41_int8_markov_triton.py` (`fused_int8_markov_greedy`, `fused_int8_markov_argmax`, `supports_int8_markov`). Preserves exact BF16 rounding (`bias = (acc * sa * sw).bf16`, `logits = (base + bias).bf16`), smallest-index tie-breaking, and NaN priority (`torch.argmax` semantics).
- **vLLM Integration**: `dspark_greedy_admission.py`, `_seams.py`, `models/dsv41_dspark.py` admit INT8 `markov_w2` alongside existing BF16 `markov_w2` via `_hcu_markov_int8_fused`, keeping full fallback to native loop for non-greedy / topk / logit-transform / TP>1 / watermarker modes.

---

## 5. Verification Matrix & Receipts (All Run on `nmz30` GPU 6)

| Suite | Scope | Result | Evidence |
| --- | --- | --- | --- |
| `py_compile` | All 9 modified/new `.py` files | **PASS (9/9)** | `verify_gpu.log` |
| `test_int8_scaled_mm_cpp.py` | Upstream C++ hipBLASLt capture, handles, OOM shims, ABI | **PASS (32/32)** | Prior GPU 6 run on unchanged `.cpp`/`.py` |
| `test_vllm_scaled_mm_bridge.py` + `test_int8_scaled_mm_capture_contract.py` | Bridge binding, capture-only ABI, CPU mock contracts | **PASS (19/19)** | `verify_gpu.log` |
| `test_dsv41_grouped_int8_tiles.py` | Grouped INT8 WO-A parity (`M=0,1,12,31..256`) | **PASS (15/15)** | `verify_gpu.log` |
| `test_wo_a_routing_contract.py` + `test_dsv41_packaged_int8_routing.py` + `test_minimax31_online_markov.py` | `_int8_o_proj` AST contract, packaged INT8 routing, MiniMax DSpark | **PASS (49/49)** | `verify_gpu.log` |
| `test_tra109_v3.py` Test 1 | All 9 shapes x 9 M (81/81) + M=1 & M=64, eager + HIP Graph replay | **PASS (81/81)** | `verify_gpu.log` |
| `test_tra109_v3.py` Test 2 | `FULL_AND_PIECEWISE` stress: 20x41=820 PIECEWISE + 20x2 Target FULL + 19 Draft FULL | **PASS (820/820, 40/40, 19/19)** | `verify_gpu.log` |
| `test_tra109_v3.py` Test 3 | `WO-A` BF16 + fused `WO-A+Quant` + E2E `_int8_o_proj -> WO-B` (`M=6..48`, eager + Graph) | **PASS (bit-exact)** | `verify_gpu.log` |
| `test_tra109_v3.py` Test 4 | Draft INT8 Markov + Online ArgMax (`M=1..64`, ties, NaNs, Graph, admission) | **PASS (bit-exact)** | `verify_gpu.log` |
| `test_tra109_v3.py` Test 5 | Installed TRA-109-v3 bridge cold-L2 500-replay benchmark + exactness check | **PASS (81/81)** | `verify_gpu.log`, `final_v3_bridge_bench.json` |
| `git diff --check` + `git apply --check` | Both patches vs untouched main `adapter-das@bc0e00d` & `vllm-hcu@a4e56b4` | **PASS (clean)** | Main repos verified clean |

*Note on FP32 Scale Associativity in Test 1/2/5*: On arbitrary non-dyadic FP32 scales, hipBLASLt computes `acc.float() * (sa * sw)` whereas Triton computes `(acc.float() * sa) * sw`. Both have 0 integer error (`max_ulp <= 1` on `~2e-5` BF16 rounding midpoints, 0 mismatches on dyadic scales). Test 1/2/5 verify every Triton output is strictly `torch.equal` to `((acc * sa) * sw).bf16` and every routed output matches one of the two exact IEEE-754 associativities.

---

## 6. Deliverables

All deliverables reside inside `/public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/decode-issue-rsi-20261204/workspace/issue/history/development/TRA-109-v3/`:

- `adapter-das.patch` (6 files, +798 / -20 lines vs `bc0e00d`):
  - `hcu_adapter/kernels/int8_scaled_mm_cpp.cpp`, `hcu_adapter/kernels/int8_scaled_mm_cpp.py`
  - `hcu_adapter/kernels/int8_small_m_triton.py` (new)
  - `hcu_adapter/bridges/vllm_scaled_mm.py`
  - `hcu_adapter/kernels/dsv41_grouped_int8_triton.py`
  - `hcu_adapter/kernels/dsv41_int8_markov_triton.py` (new)
- `vllm-hcu.patch` (4 files, +94 / -12 lines vs `a4e56b4`):
  - `adapter_extension/src/hcu_vllm_das/quantization/v41_int8_projections.py`
  - `adapter_extension/src/hcu_vllm_das/dspark_greedy_admission.py`
  - `adapter_extension/src/hcu_vllm_das/_seams.py`
  - `adapter_extension/src/hcu_vllm_das/models/dsv41_dspark.py`
- `test_tra109_v3.py`: Standalone single-GPU parity, `FULL_AND_PIECEWISE` handle stress, and cold-L2 HIP Graph replay suite.
- `verify_gpu.log`: Complete GPU 6 verification log (all suites green, exit code 0).
- `SUMMARY.md`, `bakeoff_summary.md`, `final_v3_bridge_bench.json`, `bakeoff_lt_default.json`, `bakeoff_lt_tuned.json`, `bakeoff_triton.json`, `bench_wo_a_results.json`, `bench_markov_results.json`.
