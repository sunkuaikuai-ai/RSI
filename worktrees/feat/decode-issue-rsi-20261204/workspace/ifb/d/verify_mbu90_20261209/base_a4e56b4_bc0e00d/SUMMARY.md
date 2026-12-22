# Fresh 8-GPU Decode Baseline (`vllm-hcu@a4e56b4` + `adapter-das@bc0e00d`)

## Goal & Verdict

Establish a clean standalone 8-GPU Decode MBU baseline on `nmz10` (`HCU[0..7]`, container `vllm_033_1204_test_laibao`, port `6543`, no RSIPod) using `vllm-hcu@a4e56b4` (`HCU_DSV41_LL_SHARED_OVERLAP=aux`) and `adapter-das@bc0e00d` (containing upstream PR #303 hipBLASLt INT8 graph capture and PR #300 Mega mHC), capture 8-rank Torch Profiler traces, and leave the clean service running.

- **Measured Target Graph & Modeled MBU (8 ranks, 40 complete Target Graphs, `27.475 ms` normalized HBM time)**:
  - Pooled median Target Graph: **`61.171 ms`** (range `60.958–77.772 ms`; M24 median `61.125 ms` [23 graphs], M30 median `61.276 ms` [17 graphs]).
  - Modeled MBU: **`44.915%`** (M24 `44.949%`, M30 `44.838%`).
  - Shared-expert dual-stream overlap (`TRA-108 aux`): **`1600 / 1600` layers** (`40 / 40` graphs across all 8 ranks) executed `swiglu_clamp_quant_kernel` on the auxiliary stream before `deep_ep::internode_ll::dispatch` send.
- **Did PR #303 outperform `TRA-109-v2`? NO.**
  - Inside captured Decode Target Graphs, **PR #303 hipBLASLt INT8 ran `0 / 210` times** across all 8 ranks (and `0 / 24` inside DSpark Draft graphs). All `210 / 210` calls fell back to stock Triton `scaled_mm_kernel` (`10.276 ms` on `dp0`, M24 `10.192 ms`, M30 `10.220 ms`).
  - Compared against prior record `TRA-108 aux + TRA-109-v2` (`59.693 ms` / `46.028%` MBU; `dp0` `scaled_mm` `7.887 ms`), this fresh baseline is **`+1.478 ms` slower (`-1.113 pp` MBU)** on Target Graph, driven by **`+2.389 ms` slower `scaled_mm`** (partially offset by `-0.226 ms` on `_grouped_int8` WO-A and `-0.217 ms` on Router `MT64x16x32`).
  - PR #303's compiled `.so` (`/root/.cache/hcu_adapter/int8_lt/83472f3af69913ac2386f5a9/kernel.so`) **did** execute in eager mode (`6 / 6` calls to `Cijk_Alik_Bljk_I8BS_MT256x64x128_..._bias_channelwise`, `0.589 ms` median), matching prior `a625e68` (`0.590 ms`).
  - **Code-grounded root cause (inferred from `int8_scaled_mm_cpp.cpp` + `cudagraph_utils.py` + `vllm_server.log`)**: Under `VLLM_USE_BREAKABLE_CUDAGRAPH=1` + `FULL_AND_PIECEWISE`, vLLM captures all 20 breakable `PIECEWISE` sizes `[6..252]` (~41 subgraphs/size) **before** capturing the 20 Target `FULL` graphs and 19 DSpark Draft `FULL` graphs. Those live PIECEWISE subgraphs exhaust `int8_scaled_mm_cpp.cpp`'s hard budget `max_capture_handles = 128` (and `capture_spares_per_stream = 4`), causing `capture_handle()` to return `nullptr` and fall back to Triton `scaled_mm_kernel` for every Target/Draft `FULL` graph. (Whether M24/M30 shapes also miss zero-workspace hipBLASLt heuristics was not probed separately to avoid disturbing the live `nmz10` service.)
  - **End-to-end throughput note**: Clean 2-round throughput (`1947.59–1978.55 tok/s`, mean `1963.07 tok/s`) exceeded prior RSIPod `TRA-108 aux + TRA-109-v2` (`1878.89 tok/s`) because `mean_ttft_ms` was `1.30–1.34 s` faster (`9,414–9,458 ms` vs `10,757 ms`, cutting ~2.0 s from total wall duration without RSIPod worker-extension overhead), whereas steady-state Decode Mean/P95 TPOT (`16.994 / 18.508 ms` vs `16.812 / 18.262 ms`) and Target Graph (`61.171 ms` vs `59.693 ms`) confirm `TRA-109-v2` was faster in Decode.

## Environment & Service Status

- Host / Container / Port: `nmz10` / `vllm_033_1204_test_laibao` / `127.0.0.1:6543` (`HCU[0..7]`)
- Repos (verified clean & untouched):
  - `vllm-hcu`: `a4e56b4` (`HCU_DSV41_LL_SHARED_OVERLAP=aux`)
  - `adapter-das`: `bc0e00d` (PR #300 Mega mHC global default + PR #303 hipBLASLt INT8 graph capture)
- Routing / Workload: `VLLM_MOE_ROUTING_SIMULATION_STRATEGY=uniform_random`, `DecodeBenchConnector` (`fill_mean=0.0, fill_std=0.0`), `synthetic_acceptance_rates=[0.6,0.6,0.6,0.6,0.6]`, `128K (131072) / 1024 / C64 / N96`, `seed=0`, `temperature=0`, standalone (no RSIPod).
- Running Service State (verified post-benchmark): `server_pid=760489` alive, `/health` HTTP `200`, 16/16 DP8 `running`/`waiting` metrics = `0`, HCU[0..7] VRAM `85%`.

## End-to-End Benchmark Results (`128K / 1024 / C64 / N96`)

All 3 rounds completed **96/96 requests, 0 failed, 12,582,912 input tokens, 98,304 output tokens**.

| Run | Profiled | Duration (s) | Mean / P95 TTFT (ms) | Mean / P95 / P99 TPOT (ms) | Mean / P95 / P99 ITL (ms) | Output tok/s |
| --- | :---: | ---: | ---: | ---: | ---: | ---: |
| `round0_profile` | Yes | 51.39 | 9847.9 / 21641.9 | 17.231 / 18.642 / 18.847 | 68.917 / 83.298 / 153.877 | 1912.82 |
| `round1_clean` | No | 50.47 | 9458.1 / 20845.7 | 17.043 / 18.627 / 18.981 | 67.760 / 82.571 / 151.048 | 1947.59 |
| `round2_clean` | No | 49.68 | 9413.6 / 20841.5 | 16.945 / 18.389 / 19.008 | 67.704 / 82.108 / 150.794 | 1978.55 |
| **Clean 2-round mean (range)** | **No (n=2)** | **50.08 (49.68–50.47)** | **9435.8 (9413.6–9458.1)** | **16.994 (16.945–17.043) / 18.508 (18.389–18.627)** | **67.732 (67.704–67.760) / 82.339 (82.108–82.571)** | **1963.07 (1947.59–1978.55)** |
| Prior Base (`91d593c`+`a625e68`, RSIPod, n=1) | No | — | — | 17.497 / 18.853 | 69.773 / 88.073 | 1845.99 |
| Prior Record (`TRA-108 aux + TRA-109-v2`, RSIPod, n=1) | No | 52.32 | 10757.0 / 22394.6 | 16.812 / 18.262 | 67.066 / 85.381 | 1878.89 |

## 8-Rank Torch Profiler Summary (`27.475 ms` Normalized HBM Time)

| Rank | Rows Captured | Graphs | Median Target Graph (ms) | Range (ms) | Modeled MBU (%) |
| --- | --- | ---: | ---: | ---: | ---: |
| DP0 | `[30, 30, 30, 30, 30]` | 5 | 61.274 | 61.169–77.687 | 44.84% |
| DP1 | `[30, 30, 30, 30, 30]` | 5 | 61.276 | 61.173–77.695 | 44.84% |
| DP2 | `[30, 30, 30, 30, 30]` | 5 | 61.278 | 61.173–77.772 | 44.84% |
| DP3 | `[24, 24, 24, 30, 30]` | 5 | 61.083 | 60.978–61.330 | 44.98% |
| DP4 | `[24, 24, 24, 24, 24]` | 5 | 61.142 | 61.033–77.636 | 44.94% |
| DP5 | `[24, 24, 24, 24, 24]` | 5 | 61.131 | 60.969–77.620 | 44.94% |
| DP6 | `[24, 24, 24, 24, 24]` | 5 | 61.125 | 60.958–77.607 | 44.95% |
| DP7 | `[24, 24, 24, 24, 24]` | 5 | 61.128 | 60.986–77.556 | 44.95% |
| **Pooled 8-rank (M24+M30)** | **23× M24, 17× M30** | **40** | **61.171** | **60.958–77.772** | **44.915%** |
| Prior Record (`TRA-108 aux + TRA-109-v2`) | 21× M24, 19× M30 | 40 | 59.693 | 59.524–77.763 | 46.028% |

## `dp0` Per-Module Kernel Breakdown (Median Target Graph, `M=30`)

Both traces measured at `dp0` median `M=30` Target Graph (`new`: corr `5880`, span `61.274 ms`; `prior`: corr `5955`, span `59.720 ms`). Note that kernel sums exceed graph span because `HCU_DSV41_LL_SHARED_OVERLAP=aux` overlaps shared-expert kernels on an auxiliary stream with DeepEP LL dispatch/combine.

| Module / Kernel Group | New Base (`a4e56b4`+`bc0e00d`) | Prior Record (`TRA-108 aux + TRA-109-v2`) | Delta (New − Prior) |
| --- | ---: | ---: | ---: |
| **Target Graph Span (`dp0` M30 median)** | **61.274 ms** | **59.720 ms** | **+1.554 ms** |
| DeepGEMM W4A8 (`80x`) | 18.983 ms | 18.968 ms | +0.015 ms |
| **`scaled_mm` total (`210x`)** | **10.276 ms** | **7.887 ms** | **+2.389 ms** |
| — Triton `scaled_mm_kernel` | 10.276 ms (`210x`) | 7.887 ms (`210x`) | +2.389 ms |
| — PR #303 hipBLASLt INT8 (`Cijk_*I8*`) | **0.000 ms (`0x`)** | 0.000 ms (`0x`) | 0.000 ms |
| **FlashMLA total (`80x`)** | **5.421 ms** | **5.442 ms** | **-0.021 ms** |
| — `flash_fwd_splitkv_mla_fp8_sparse_kernel` (`40x`) | 4.936 ms | 4.959 ms | -0.023 ms |
| — `flash_fwd_mla_combine_kernel` (`40x`) | 0.485 ms | 0.483 ms | +0.002 ms |
| **Router `MT64x16x32` (`40x`)** | **3.719 ms** | **3.935 ms** | **-0.216 ms** |
| DeepEP LL `combine` (`80x`) | 3.637 ms | 3.590 ms | +0.047 ms |
| **FP4 Paged Logits (`8x` + metadata)** | 3.332 ms | 3.335 ms | -0.003 ms |
| **`gatherTopK` (`40x sbtopk` + `1x mbtopk`)** | **3.327 ms** (`3.286 + 0.041`) | **3.397 ms** (`3.356 + 0.041`) | **-0.070 ms** |
| mHC (`77x _boundary_partials` + `77x _mix_reduce` + misc; `tokens<=64` retains boundary path per PR #300) | 2.615 ms | 2.676 ms | -0.061 ms |
| DeepEP LL `dispatch` (`80x`) | 1.974 ms | 1.914 ms | +0.060 ms |
| Grouped INT8 WO-A (`_grouped_int8`, `40x`) | 1.319 ms | 1.545 ms | -0.226 ms |

## Artifacts

All outputs live strictly under `/public2/home/laibao/pkg/dcu/project/deepseekv4.1-flash/opt-aiopt1086-1202/worktrees/feat/decode-issue-rsi-20261204/workspace/ifb/d/verify_mbu90_20261209/base_a4e56b4_bc0e00d/`:

- Launch scripts & logs: `serve_base.sh`, `inner_serve.sh`, `serve_base.log`, `vllm_server.log`, `server.pid`, `models.json`
- Benchmark driver & results: `run_bench_base.sh`, `run_bench_base.log`, `round0_profile/`, `round1_clean/`, `round2_clean/`
- Profiler traces (8 ranks): `torch_profiler/dp[0-7]_pp0_tp0_dcp0_ep[0-7]_rank0.*.pt.trace.json.gz`
- Analysis & summaries: `analyze_traces.py`, `summary.json`, `SUMMARY.md`
