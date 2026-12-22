# TRA-114-v2 (MegaFusion) Summary

## Overview

TRA-114-v2 collapses tiny-op kernel launches and intermediate HBM round-trips across four DeepSeek-V4.1-Flash Decode targets on Hygon BW1100 (`gfx938`, 64 CUs, 8 MB L2). Every sub-optimization was developed in isolated clones under `workspace/issue/history/development/_lanes/TRA-114-v2/` and verified on `nmz30 HCU[3]` (`vllm_033_1126_laibao`) across all 20 capture buckets (`M = 6..252`) plus `M = 1` and `M = 5` under both eager execution and HIP Graph replay (`delta_alloc == 0`).

## Measured Single-GPU Cold-L2 Savings (`M = 30`, BW1100 `gfx938`)

All latencies below are measured via HIP Graph replay cycling 8 independent weight/cache sets per operator to defeat the 8 MB L2 cache (`gpu_bench.log`). Real 8-GPU M2 serving-trace (`cand_tra121_109v31_112v3`, `dp1 M=30`, `50.48 ms`) estimates are explicitly marked `inferred`.

| Sub-Opt | Scope per Decode Step | Launches | Cold-L2 Base (`measured`) | Cold-L2 New (`measured`) | Speedup (`measured`) | Cold-L2 Save (`measured`) | M2 Serving Est. (`inferred`) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **1. mHC 5-in-1 Layer-Boundary** | 80 seams (40 MoE->Attn + 40 Attn->MoE) | ~314 -> ~160 | 2.938 ms | 1.810 ms | 1.62x | +1.128 ms | ~3.87 -> ~1.90 ms (~1.97 ms) |
| **2A. Q/KV RMSNorm + Token-INT8** | 40 attention + 8 indexer consumers | 88 -> 40 | 0.235 ms | 0.120 ms | 1.96x | +0.115 ms | ~0.65 -> ~0.15 ms (~0.50 ms) |
| **2B. Q-RoPE + KV-RoPE-UE8M0-Insert** | 40 attention layers | 80 -> 40 | 0.493 ms | 0.292 ms | 1.69x | +0.200 ms | ~1.10 -> ~0.35 ms (~0.75 ms) |
| **2C. Mask-Copy + Inverse RoPE Fix** | 40 attention layers | 80 -> 40 | 0.616 ms | 0.223 ms | 2.76x | +0.392 ms | ~0.67 -> ~0.23 ms (~0.44 ms) |
| **3A. MLA Selector + Plan Hoisting** | 40 layers (1 SWA + 8 indexer groups) | 80 -> 18 | 0.249 ms | 0.061 ms | 4.10x | +0.188 ms | ~0.56 -> ~0.13 ms (~0.43 ms) |
| **3B. Dead `rotate_bf16` + `FillFunctor<int>`** | 8 FP4 indexer layers | ~112 -> 0 | 0.323 ms | 0.001 ms | 354x | +0.322 ms | ~0.72 -> ~0.00 ms (~0.72 ms) |
| **4. Compressor BF16->FP32 Split-K GEMM** | 4 compressor layers (3x N=1024, 1x N=512) | 4 -> 8 | 0.325 ms | 0.062 ms | 5.20x | +0.262 ms | ~0.40 -> ~0.07 ms (~0.33 ms) |
| **Total Targeted Ops** | Full 40-layer Decode step | ~758 -> ~306 (-452) | **5.178 ms** | **2.570 ms** | **2.01x** | **+2.608 ms** | **~7.97 -> ~2.83 ms (~5.1 ms)** |

### Multi-Bucket Cold-L2 Scaling (`measured`)

| Bucket `M` | Sub-Opt 1 (80 seams) | Sub-Opt 2A (40x) | Sub-Opt 2B (40x) | Sub-Opt 2C (40x) | Sub-Opt 4 (4x) |
| --- | --- | --- | --- | --- | --- |
| `M = 6` | 2.530 -> 1.437 ms (1.76x) | 0.230 -> 0.116 ms (1.98x) | 0.334 -> 0.134 ms (2.49x) | 0.255 -> 0.128 ms (1.99x) | 0.147 -> 0.058 ms (2.53x) |
| `M = 12` | 2.556 -> 1.451 ms (1.76x) | 0.230 -> 0.117 ms (1.97x) | 0.392 -> 0.193 ms (2.03x) | 0.347 -> 0.158 ms (2.20x) | 0.147 -> 0.058 ms (2.53x) |
| `M = 30` | 2.938 -> 1.810 ms (1.62x) | 0.235 -> 0.120 ms (1.96x) | 0.493 -> 0.292 ms (1.69x) | 0.616 -> 0.223 ms (2.76x) | 0.325 -> 0.062 ms (5.20x) |
| `M = 48` | 3.365 -> 2.353 ms (1.43x) | 0.251 -> 0.125 ms (2.02x) | 0.626 -> 0.438 ms (1.43x) | 0.879 -> 0.307 ms (2.86x) | 0.326 -> 0.072 ms (4.53x) |
| `M = 64` | 3.909 -> 2.640 ms (1.48x) | 0.256 -> 0.130 ms (1.97x) | 0.792 -> 0.608 ms (1.30x) | 1.133 -> 0.391 ms (2.90x) | 0.325 -> 0.076 ms (4.28x) |
| `M = 120` | 5.839 -> 3.741 ms (1.56x) | 0.312 -> 0.183 ms (1.71x) | 1.172 -> 1.039 ms (1.13x) | 2.258 -> 0.686 ms (3.29x) | 0.259 -> 0.113 ms (2.29x) |
| `M = 252` | 10.140 -> 6.371 ms (1.59x) | 0.402 -> 0.301 ms (1.33x) | 2.384 -> 2.245 ms (1.06x) | 4.932 -> 1.558 ms (3.17x) | 0.354 -> 0.205 ms (1.73x) |

## Technical Design per Sub-Optimization

1. **Sub-Opt 1 (mHC 5-in-1 Layer-Boundary)**
   - Stage 1 (`_boundary_partials_packed` in `hcu_adapter/kernels/mhc_boundary_triton.py`) prepacks `fn [24, 20480]` into `[160, 4, 32, 32]` FP32 with weakref+version caching (invalidated on `prepare_weight_mutation`), removes 4-way simultaneous weight prefetch VGPR pressure, uses `matrix_instr_nonkdim=16` with adaptive `BLOCK_M` (`16` for `M <= 48`, `32` for `M <= 64`, `64` for `M > 64`), and optionally fuses `xa + xb` via `rms_int8_scope.publish_deferred_add` (`ct_w4a8_overlap.py:bind_deferred_add`) to eliminate `CUDAFunctor_add<BFloat16>` between `MoERunner` and the next non-Engram layer.
   - Stage 2 (`hcu_adapter/kernels/mhc_stage2_cpp.py`) runs a Dual-CTA HIP kernel (`grid=(M, 2)`, `block=640` for `M < 256` and `256` for `M >= 256`). `task == 0` runs the exact `hipcub::BlockReduce<float, 1024>` RMSNorm + BF16 + symmetric INT8 path (0 differing bytes vs `rms_int8_cpp.exact_rms_int8_kernel`). `task == 1` concurrently performs 20-group parallel partial reduction and a pure-register 4-lane AMD DPP (`0xB1`/`0x4E`) + wave64 `__shfl` Sinkhorn loop.
   - `vllm-hcu/adapter_extension/src/hcu_vllm_das/rms_int8.py` enables `decoder.fuse_seam_norm = True` on eligible `HcuV41Fp4DecoderLayer` instances so both MoE->Attn (`attn_norm` + `fused_wqa_wkv`) and Attn->MoE (`ffn_norm` + `shared_experts.gate_up_proj`) consume prequantized `(codes, scales)` through `rms_int8_scope` without modifying `models/v41_pcp.py`.

2. **Sub-Opt 2 (QKV and Attention Pre/Post Fusions)**
   - **2A** (`qkv_norm_token_int8_triton.py` + `qnorm_token_int8.py` + `fp4_indexer.py`). Fused `grid=(M, 2)` Triton kernel computes Q/KV RMSNorm and IEEE round-to-nearest-even (`tl.extra.hip.libdevice.rint`) symmetric INT8 quantization of `qr` in one 3.01 us launch for all 40 `Fp4Attention` layers, sharing `(qr_int8, qr_scale)` with `indexer.wq_b` on the 8 indexer layers.
   - **2B** (`qkv_split.py`). Single-launch `_q_kv_rope_fused_512[(M, 17)]` runs Q-RoPE (`pid1 in 0..15`) concurrently with bit-exact 584-byte `fp8_ds_mla` KV-RoPE + 7x64 UE8M0 OCP-FP8 quantization (`pid1 == 16`), including the gfx938 `col % 16 == 0` unfused lane boundary and `1e-4 / 448` minimum UE8M0 scale clamp.
   - **2C** (`mla_decode_rope_tiles_triton.py` + `mla_decode_rope_triton.py`). Serving logs (`vllm_server.log` on `nmz10`) showed `qualify_inverse_rope` refusing `_mask_copy_inverse_rope_heads` across all 8 ranks due to 1 of 5,505,024 bytes differing at `rows=42, heads=128, extra=False` (odd-lane FMA contraction choice). Adding explicit `FMA_MODE` (`0..5`, `enable_fp_fusion=False` for explicit modes) and probing them in `qualify_inverse_rope` locks `FMA_MODE=1` (`tl.fma(a, cos, b*sin)`, `tl.fma(b, cos, -(a*sin))`) with 0 differing bytes, restoring the 2.76x fused writeback.

3. **Sub-Opt 3 (Step-Level Hoisting and Dead-Work Elimination)**
   - **3A** (`mla_sparse_decode_dtk.py`). Forward-context-scoped cache holds strong tensor references for the duration of one step or Graph capture, collapsing 40x SWA selector compaction to 1x, 38x TopK selector compaction to 8x, and 40x `_fresh_native_plan` to 9x (80 -> 18 launches, 62 eliminated, 100% bitwise exact).
   - **3B** (`fp4_indexer.py` + `fp4_indexer_lightop.py`). `Fp4Query` defers `rotate_bf16(q, positions, cos_sin)` until `.bf16` is actually read (prefill only), eliminating ~88 dead PyTorch ops and 8 `Memcpy DtoD` copies in pure Decode. `execute()` skips `out[:n].fill_(-1)` on pure-decode rows overwritten by `_select()` (8 `FillFunctor<int>` eliminated) and replaces `torch.zeros_like(lengths)` with a pre-warmed read-only `_zero_starts` slice (8 `FillFunctor<int>` eliminated).
   - **Transparent audit of remaining ops**. Of the ~110 `FillFunctor<int>` calls in the M2 serving trace, 80 originate inside the prebuilt `deep_ep` binary wheel (`low_latency_dispatch`/`combine`) and cannot be removed from Python/adapter repos. The remaining `Memcpy DtoD` calls in `indexer_topk_lightop.py` were intentionally untouched to preserve zero file overlap with `TRA-112-v3`.

4. **Sub-Opt 4 (Compressor `BF16 x BF16 -> FP32` Split-K GEMM)**
   - Trace neighbor inspection revealed `MT128x128x32` (`Cijk_Alik_Bljk_BSS_BH_MT128x128x32`, 81-95 us x 4) is `torch.mm(hidden_states, compressor.fused_wkv_wgate.weight.T, out_dtype=torch.float32)` (`BSS` = BF16 inputs, FP32 output), where rocBLAS falls back to non-split-K `GSU1` (only 8 CTAs on 64 CUs).
   - `compressor_gemm_triton.py` (`BM=32, BN=64, BK=64, SPLIT_K=8` for `M <= 64` or `N=512, M<=128`, `SPLIT_K=4` otherwise) plus deterministic FP32 reduction cuts `M=30` latency from 81.20 us -> 16.24 us (`N=1024`, 5.00x) and 81.17 us -> 13.74 us (`N=512`, 5.91x), with max FP32 abs error `9.54e-6`.

## Verification Summary (`test_tra114_v2.py`, `gpu_bench.log`)

- **L1 Parity across all 22 `M` values (`M = 1, 5, 6, 12, ..., 252`) + HIP Graph replay (`delta_alloc == 0`)**
  - Sub-Opt 1 `res_out`, `y_normed`, `q_int8`, `q_scales` -> **0 differing bytes** (100% bit-exact). Sinkhorn `post/comb/pre` max abs error `3.58e-7 / 1.19e-7 / 5.96e-8`. Edge cases (`x=None` Engram, `previous=None` Layer 0, `norm_weight=None`, `emit_int8=False`, deferred-add scope) passed.
  - Sub-Opt 2A `kv_bf16`, `qr_int8`, `qr_scale` -> **0 differing bytes**.
  - Sub-Opt 2B `q_out` and full `cache_backing` (`bs={32,64}`, padded/unpadded, `slots=-1`, zero/tiny values) -> **0 differing bytes**.
  - Sub-Opt 2C `output` (`H={64,128}`, `extra={False,True}`) -> **0 differing bytes** (`FMA_MODE=1` admitted).
  - Sub-Opt 3A 40-layer selectors + native plans + real `flash_mla_with_kvcache` output -> **0 differing bytes** (80 -> 18 launches).
  - Sub-Opt 3B lazy `Fp4Query` -> 0 decode ops, **0 differing bytes** on prefill `.bf16`.
  - Sub-Opt 4 FP32 output (`N={512,1024}`) -> max abs error `9.54e-6`.

## Patch Cleanliness and Sibling Compatibility

- Clean patches pass `git apply --check` against untouched main repos (`adapter-das@bc0e00d`, `vllm-hcu@a4e56b4`, `kernels/lightop@c43e7fc7`). No `lightop.patch` required.
- **`vllm_033_1204` compatibility folded in (`wave3_vllm033_1204_compat.patch`)**: `fp4_indexer.py` falls back across `vllm.utils.multi_stream_utils` / `vllm.utils.torch_utils` for `execute_in_parallel`, and `ct_w4a8_overlap.py:bind_deferred_add` guards `hasattr(MoERunner, "_process_moe_output")` so `vllm_033_1204` skips deferred-add cleanly while keeping mHC seam norm active. Verified on 8-GPU `nmz10` Wave 3 (`42.918 ms` / `64.018%` MBU, HumanEval `157/164 = 95.73%`).
- **File overlap matrix** (automated check against all 5 sibling patches)
  - vs `TRA-121` -> **ZERO file overlap**
  - vs `TRA-109-v3.1` -> **ZERO file overlap** (composes seamlessly via `torch.ops.vllm.int8_scaled_mm_func` in `rms_int8_scope`)
  - vs `TRA-112-v3` -> **ZERO file overlap**
  - vs `TRA-122` -> **ZERO file overlap**
  - vs `TRA-108-dbo` -> **ZERO file overlap** (deferred-add explicitly skips `shared.enable_dbo == True`)
- `nmz30 HCU[3]` confirmed idle (`0.0%` util, `0%` VRAM).

## Principles Applied

- **Explain the Number**. Checking why initial BF16-output compressor GEMM ran in 14.6 us while the trace showed 95 us exposed `out_dtype=torch.float32` (`BSS` `GSU1`), turning a 0.62x miss into a 5.20x win. Checking why Stage 2 took 10.06 us vs 8.03 us exposed `volatile` LDS overhead in Sinkhorn, replacing it with wave64 `__shfl` for another -2 us/seam.
- **Attack the Premise**. Reading `vllm_server.log` exposed that `_mask_copy_inverse_rope_heads` was silently refused by 1 byte on `nmz10`, and reading `fp4_indexer_lightop.py` exposed `rotate_bf16` was 100% dead in Decode.
- **Prove It Works**. Testing all 22 capture buckets caught a single 1-byte mismatch at `bs=64, M=216, rcol=32` in Sub-Opt 2B, leading straight to the missing `r_col % 16 == 0` unfused KV-RoPE lane boundary.
- **Exhaust the Design Space**. Rejected 1-CTA-per-token HIP (`108 us`), scalar HIP Stage 1 (`97-352 us`), row-major partials (`+6.2 us`), and 64-CTA split (`24.15 us`) before converging on packed `BK=32` Stage 1 + Dual-CTA `hipcub` + register DPP4/`__shfl` Stage 2 (`22.1-23.2 us` at `M=30`).

## Deliverables

- `workspace/issue/history/development/TRA-114-v2/adapter-das.patch`
- `workspace/issue/history/development/TRA-114-v2/vllm-hcu.patch`
- `workspace/issue/history/development/TRA-114-v2/test_tra114_v2.py`
- `workspace/issue/history/development/TRA-114-v2/gpu_bench.log`
- `workspace/issue/history/development/TRA-114-v2/SUMMARY.md`
