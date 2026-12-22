# TRA-122: W4A8 Masked MoE Adaptive Streaming & Fused W13 SiLU-Clamp-Quant

## Scope & Constraints
- **Target**: DeepSeek-V4.1-Flash Decode (`E=48` Target / `E=16` Draft, `W13: 5120->4608`, `_clamped_int8_2304 (limit=10.0)`, `W2: 2304->5120`) on BW1100 (`gfx938`, 64 CUs, 8 MB L2).
- **Path**: Strictly retains `DeepGEMM + DeepEP LL` (`HcuCTMaskedExperts`), zero MegaMoE, zero weight repacking, zero global site-packages or main-repo edits.
- **Verification hardware**: `nmz30` `HIP_VISIBLE_DEVICES=6` inside container `vllm_033_1126_laibao`.

## Root-Cause Analysis (Measured Hardware Roof vs Stock)
- **Measured HBM roof on HCU[6]**:
  - Linear `buffer_load_dwordx4 slc` (566.23 MB): `264.83 us` (`2138.1 GB/s`).
  - N32 tiled W4 weight read roof (B-only): `281.44 us` (`2011.9 GB/s`) for W13 (`566.23 MB/L`), `140.90 us` (`2009.3 GB/s`) for W2 (`283.12 MB/L`).
  - Live `dp0` trace (`20261208_132516_p5rfjE`): `W13 = 12.482 ms` (`312.0 us/L`, `290.4..343.4 us` — `53 us/L` skew variance) + `_clamped_int8_2304 = 0.423 ms` (`10.6 us/L`) + `W2 = 6.389 ms` (`159.7 us/L`) = **`19.294 ms` / 40L**.
- **Four bottlenecks identified in stock `MODE=1162 PM=8` (`m_grouped_w4a8_gemm_nt_masked_hipc.cu`) + `_clamped_int8_2304`**:
  1. **No `E=48` / `E=16` `gfx938` CU64 config JSONs**: Fell back to `DEFAULT_CU64.json` (`MODE=1162`, fixed `BM=16`, `PM=8`). Any hot expert with `17..32` rows suffered 2x weight re-reads plus tail-wave quantization (explaining the `53 us/L` live variance).
  2. **Non-streaming output stores**: Stock BF16 stores allocated in L2, polluting L2 and triggering write-allocate RMW (`+4..10 us/L` on W13/W2).
  3. **Full `gateup` BF16 HBM round-trip**: Writing and re-reading `[E, M_pad, 4608]` BF16 (`2x` width) between W13 and `_clamped_int8_2304`, plus separate SiLU-clamp compute.
  4. **Compile-time `ENABLE_OVERLAP` specialization**: Keeping `enable_overlap` runtime-branched caused AMDGPU LLVM to emit `s_waitcnt vmcnt(0); s_barrier` and push SGPRs from `73 -> 81`, costing `+13.6 us` on W2 (`148.6 -> 162.2 us`). Specializing `template <..., bool ENABLE_OVERLAP>` eliminated the overhead completely while preserving the exact SBO `signal` contract (`(64, 2 * (N / 256))`).

## Implemented Optimizations
1. **`deepgemm.patch`** (against `kernels/deepgemm` `6640a76`):
   - Added [`w4a8_masked_adapt32_fused.inc.cuh`](csrc/arch/gfx936_gfx938_shared/hipc_w4a8/w4a8_masked_adapt32_fused.inc.cuh):
     - **Adaptive BM16/32 Streaming Pure Modes (`MODE=1325` 2-stage B `46 VGPR / 73 SGPR`, `MODE=1326` 4-stage B `54 VGPR / 75 SGPR`, `0B` spill)**: 8 warps, `BLOCK_N=256`, warp-parallel prefix sum, double-buffered LDS-A, streaming `SLC` weight loads and output stores, per-expert runtime `BM16`/`BM32` K-loop selection (zero weight re-read up to 32 rows), and compile-time specialized SBO `enable_overlap` (`signal`).
     - **Fused W13 Op (`m_grouped_w4a8_gemm_nt_masked_silu_clamp_quant_hipc`)**: Paired Gate+Up (`+n_half*32` byte offset, zero weight repacking) adaptive BM16/32 GEMM + clamped `SiLU(gate)*up` + per-row `amax` reduction writing half-width `ws_act [E, M_pad, N/2]` with streaming `SLC` (4-warp `18`-block mode for `expected_m <= 16` low-M/skewed decode, 8-warp `9`-block mode for `expected_m > 16`), paired with a lightweight 4-warp `21 VGPR` self-resetting per-token INT8 quantizer (`row_amax` resets to `0` per active row — zero `memset`, HIP Graph replay safe).
   - Added tuned `gfx938` CU64 configs (`E48`/`E16` x `N4608_K5120` & `N5120_K2304`), leaving `expected_m >= 56` unchanged.
2. **`vllm-hcu.patch`** (against `vllm-hcu` `a4e56b4`):
   - Wired `gemm_masked_silu_clamp_quant` in `adapter_extension/src/hcu_vllm_das/moe/ct_w4a8_runtime.py` (`get_ops()` and `HcuCTMaskedExperts`).
   - Reuses existing `workspace13` (`(e, t, max(N, K))` BF16) as `ws_act` (dead as soon as `quant_only_kernel` finishes) and `workspace2.view(torch.int8)` (`(e, t, N // 2)` BF16 = 2x bytes of `int8` `mid`) as `mid` so Core `modular_kernel`'s `workspace13`/`output` alias is never overwritten in place; pre-allocates tiny `row_amax` and `mid_scale` once in `__init__` (`0 B` replay allocation).
   - Guarded by opt-out env `HCU_DSV41_W4A8_FUSED_W13_SILU_QUANT=0` and automatic fallback when fused ABI is absent; preserves W2 SBO `forward.down` overlap path intact.

## Verification & Benchmark Results (`nmz30 HCU[6]`, HIP Graph Cold-L2)
Full GPU log: [`gpu_bench.log`](./gpu_bench.log)

### Correctness & Safety
- **L1 Exact Parity**: **100% BIT-EXACT** (`torch.equal` on raw `int8`, `float32`, `bfloat16`, `float16` bits; `0` ULP drift, `0` NaN/Inf) vs Stock `W13 (1162) -> clamped_int8_2304 / lightop -> W2 (1162)` across:
  - `Target E=48, M_pad=2048`: all 11 distributions (`all_zero`, `all1`, `all4`, `half_empty`, `uniform_3p75`, `skewed_1hot`, `skewed_4hot`, `all16`, `all24`, `all48`, `edge_bounds [0,1,15,16,17,31,32,33,48,63,64,65,128]`).
  - `Target E=48, M_pad=512` (including all-zero activations) & `Draft E=16, M_pad=512`.
- **SBO `enable_overlap` Signal**: Exact match with Stock active-band and zero-band counters for both `MODE=1325` and `MODE=1326`.
- **HIP Graph Replay & Memory**: **60/60** mutating `masked_m` replays BIT-EXACT, `row_amax` resets to `0` after every replay, **`0 bytes`** replay allocation.
- **`HcuCTMaskedExperts` Wiring**: Fused ON (`0 B` replay alloc), opt-out (`HCU_DSV41_W4A8_FUSED_W13_SILU_QUANT=0`), and missing-ABI legacy fallback all BIT-EXACT.
- **Patch Cleanliness**: `git apply --check` passes cleanly on untouched main repos (`kernels/deepgemm` `6640a76`, `vllm-hcu` `a4e56b4`).

### Cold-L2 HIP Graph Performance (`E=48, M_pad=2048`, 40 Target MoE layers)

| Distribution | Active Experts | Stock E2E (40L) | TRA-122 Fused E2E (40L) | Fused Savings (40L) | TRA-122 Pure+CQ (40L) | Eff. Weight BW |
|---|---:|---:|---:|---:|---:|---:|
| `all4` | 48/48 | `475.68 us` (`19.03 ms`) | **`461.84 us` (`18.47 ms`)** | **`-13.84 us/L` (`-0.55 ms`)** | `462.34 us` (`18.49 ms`, `-0.53 ms`) | `1839.1 GB/s` |
| `uniform_3p75` | 46/48 | `456.56 us` (`18.26 ms`) | **`438.80 us` (`17.55 ms`)** | **`-17.76 us/L` (`-0.71 ms`)** | `444.82 us` (`17.79 ms`, `-0.47 ms`) | `1855.0 GB/s` |
| `skewed_1hot` | 46/48 | `471.67 us` (`18.87 ms`) | **`445.21 us` (`17.81 ms`)** | **`-26.46 us/L` (`-1.06 ms`)** | `454.12 us` (`18.16 ms`, `-0.70 ms`) | `1828.3 GB/s` |
| `skewed_4hot` *(trace match)* | 46/48 | `483.44 us` (`19.34 ms`) | **`445.48 us` (`17.82 ms`)** | **`-37.96 us/L` (`-1.52 ms`)** | `454.94 us` (`18.20 ms`, `-1.14 ms`) | `1827.1 GB/s` |
| `all16` | 48/48 | `509.74 us` (`20.39 ms`) | **`487.86 us` (`19.51 ms`)** | **`-21.89 us/L` (`-0.88 ms`)** | `491.34 us` (`19.65 ms`, `-0.74 ms`) | `1741.0 GB/s` |
| `all24` | 48/48 | `765.26 us` (`30.61 ms`) | **`506.63 us` (`20.27 ms`)** | **`-258.62 us/L` (`-10.34 ms`)** | `513.90 us` (`20.56 ms`, `-10.05 ms`) | `1676.5 GB/s` |

- **Component breakdown on `skewed_4hot` (matching live trace `19.29 ms`)**:
  - Stock: `W13 = 314.11 us` + `CQ = 12.94 us` + `W2 = 158.54 us` -> `483.44 us` (`19.34 ms / 40L`).
  - TRA-122 Fused: `W13_fused = 293.90 us` (`-33.15 us` vs W13+CQ) + `W2_opt = 151.12 us` (`-7.42 us` vs W2) -> **`445.48 us` (`17.82 ms / 40L`, saving `-1.52 ms`, `90.8%` of tiled HBM roof)**.
- **Draft (`E=16, M_pad=512`)**: `all4` `172.05 -> 167.27 us` (`-2.8%`), `uniform` `167.01 -> 162.38 us` (`-2.8%`), `skewed_4hot` `182.61 -> 170.88 us` (`-6.4%`).

## Deliverables
- [`deepgemm.patch`](./deepgemm.patch)
- [`vllm-hcu.patch`](./vllm-hcu.patch)
- [`test_tra122.py`](./test_tra122.py)
- [`gpu_bench.log`](./gpu_bench.log)
- [`SUMMARY.md`](./SUMMARY.md)
