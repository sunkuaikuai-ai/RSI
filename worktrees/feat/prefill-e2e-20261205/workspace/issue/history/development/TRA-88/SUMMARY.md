# TRA-88-C | Gated SwiGLU + clamp + INT8 quantization

STATUS: FROZEN_GPU_VERIFIED

`lightop.patch` is based on `lightop@c43e7fc7` and passed `git apply --check` against that checkout. The BF16 2D wave dispatch requires at least 8192 launch rows and alignment for its vector loads/stores. The gate uses the host-visible launch extent. The device-side mask still limits valid rows.

On nmz16 GPU 0 (BW1101/gfx938), the isolated `build_gated/tra88_gated.so` compiled the patched LightOp translation unit and invoked its public dispatch. CUDA/HIP profiler records verified the launched kernel. Both sides received the same preallocated inputs, outputs and valid-row mask. All cases had `max_q_diff=0` and `max_s_diff=0.0`, including untouched masked tails.

| M | Valid rows | D | Kernel | Stock → gated | Speedup |
| ---: | ---: | ---: | --- | ---: | ---: |
| 4096 | 4096 | 2304 | stock | 0.1461 → 0.1463 ms | 0.999× |
| 8191 | 8191 | 2304 | stock | 0.2723 → 0.2724 ms | 0.999× |
| 8192 | 8192 | 2304 | wave | 0.2722 → 0.2006 ms | 1.357× |
| 32768 | 32768 | 2304 | wave | 1.0930 → 0.7774 ms | 1.406× |
| 65536 | 53248 | 2304 | wave | 1.8062 → 1.2535 ms | 1.441× |
| 65536 | 65536 | 2304 | wave | 2.2504 → 1.5395 ms | 1.462× |

[GPU profiler and latency log](build_gated/nmz16.log) · [Build and test script](build_gated/verify.py) · [Patch](lightop.patch)

The 4K shape launches the original kernel. These timings are single-GPU operator results. The earlier nmz10 8-GPU candidate used an ungated binary.

## Archived combined TRA-88 qualification on nmz30

The remainder describes the original combined candidate. The archived A+B patch files here are superseded by [TRA-88-B](../TRA-88-B/SUMMARY.md) and the decision in [TRA-88-A](../TRA-88-A/SUMMARY.md). The historical Part C performance below applies to the ungated wave experiment.

### Original patches and base revisions
- `vllm-hcu.patch` (167 lines, base `3dceb58`)
- `adapter-das.patch` (122 lines, base `9fcefce`)
- Original ungated LightOp patch (127 lines, base `c43e7fc7`)
- Test suite: `test_tra88.py` (executed on `nmz30` GPU 5, `BW1100 / gfx938`, container `vllm_033_1126_laibao`)

## Per-Part Summary & Real GPU Verification

### Part A — MLA QKV_A RMSNorm + Dynamic Per-Token INT8 Quant
- **Changes**:
  - Wired `lightop.mla_qkv_a_rms_norm_dynamic_per_token_quant_sglang` into `LayerSplitAttentionMixin._split_qkv_and_norm` (`vllm-hcu`, toggle `HCU_DSV41_MLA_QKV_A_FUSED_QUANT=1` default ON).
  - Extended `hcu_adapter.rms_int8_scope` with `publish_qr` / `lookup` and `HcuDSV41Int8LinearMethod._paired_input_supported` (`adapter-das`) to hand off pre-quantized `(q_int8, q_scales)` to both `wq_b` and `indexer.wq_b` (`K in {1280, 1536}` with `stride(1)==1`), eliminating 2x `vllm::rms_norm_kernel` + `.contiguous()` + 2x `per_token_dynamic_quant_int8` per layer.
- **GPU Parity & Microbench (`nmz30` GPU 5)**:
  | Shape `[T, Q+KV]` | Unfused (2x RMSNorm + Quant) | Fused LightOp | Speedup | Parity |
  |---|---:|---:|---:|---|
  | `[832, 1280+512]` | `0.0523 ms` | `0.0190 ms` | **2.75x** | `q_diff=0.0078, kv_diff=0.0039, int8_diff<=1, scale_rel=0.00e+00` |
  | `[4096, 1280+512]` | `0.2196 ms` | `0.0772 ms` | **2.84x** | `q_diff=0.0156, kv_diff=0.0078, int8_diff<=1, scale_rel=0.00e+00` |
  | `[6656, 1280+512]` | `0.2873 ms` | `0.1141 ms` | **2.52x** | `q_diff=0.0156, kv_diff=0.0156, int8_diff<=1, scale_rel=0.00e+00` |
  | `[4096, 1536+512]` | `0.1495 ms` | `0.0739 ms` | **2.02x** | `q_diff=0.0156, kv_diff=0.0039, int8_diff<=1, scale_rel=0.00e+00` |

### Part B — Eliminate FlashMLA Prefill `output.copy_(result)` & `rotate_bf16` `q.clone()` DtoD
- **Root Cause (from `trace-attribution.json`)**: `hcu_adapter/kernels/mla_sparse_prefill_dtk.py:106` copied 268 MB (`[4096, 64, 512]` BF16) via `output.copy_(result)` 80 times (**24.28 ms**), plus smaller chunks (~30.1 ms total across 200 calls). `fp4_indexer_lightop.py:355` cloned `[T, 64, 128]` before RoPE (~0.75 ms).
- **Changes**:
  - Added `zero_copy_output_scope(root)` in `mla_sparse_prefill_dtk.py` (`adapter-das`, toggle `HCU_MLA_PREFILL_ZERO_COPY=1` default ON) and wired it in `prefill_workspace.py` (`vllm-hcu`) for single-chunk pure-prefill standalone root buffers (`mxfp8_out is None`, `num_decodes == 0`, not capturing): replaces `output.copy_(result)` with O(1) `root.set_(result)`. Multi-chunk partial slices safely fall back to `output.copy_(result)`.
  - Added `inplace=True` to `rotate_bf16` in `fp4_indexer_lightop.py` and enabled it in `Fp4Indexer.forward_q` (`vllm-hcu`).
- **GPU Parity & Microbench (`nmz30` GPU 5)**:
  - `[4096, 64, 512]` (268 MB): `0.3287 ms -> 0.0009 ms` (**349.4x**, **bit-exact PASS**).
  - `rotate_bf16 [4096, 64, 128]`: `1.0660 ms -> 0.9922 ms` (**1.07x**, **bit-exact PASS**).

### Part C — Wave-per-Row `swiglu_clamp_quant_2d_wave_kernel` (`lightop`)
- **Root Cause**: Baseline trace showed `200 calls, 119.773 ms` in `swiglu_clamp_quant_kernel<BF16, 8, 512, false, false, false, true>` (`grid=(4096,1,1), block=(512,1,1)`), where `d=2304` left 44% of threads idle (`288/512`) and incurred 3 `__syncthreads()` barriers per row + shared-memory reduction.
- **Changes**:
  - Implemented `swiglu_clamp_quant_2d_wave_kernel<kHidden, kWaves=4>` in `lightop/csrc/kernels/gated_activation/fuse_silu_mul_clamp_quant.cu` for `kHidden in {1536, 2048, 2304}`: 1 wave (64 lanes) per row, 4 waves/block, 100% lane utilization (`bf16x4` vectorized loads, `int8x4` stores), **zero `__syncthreads()`**, **zero shared memory**, pure `__shfl_xor` reduction, fast `rintf`.
- **GPU Parity & Microbench (`nmz30` GPU 5, isolated `.so` in `TRA-88/build`)**:
  | Shape | Baseline (`lightop.op`) | New Wave Kernel | Speedup | Parity |
  |---|---:|---:|---:|---|
  | `M=4096, D=2304` | `0.1509 ms` | `0.1058 ms` | **1.43x** | `max_q_diff=0, max_s_diff=0.0` (**BIT-EXACT**) |
  | `M=32768 (valid=32768), D=2304` | `1.2748 ms` | `1.2264 ms` | **1.04x** | `max_q_diff=0, max_s_diff=0.0` (**BIT-EXACT**) |
  | `M=65536 (valid=53248), D=2304` | `2.6287 ms` | `1.9445 ms` | **1.35x** | `max_q_diff=0, max_s_diff=0.0` (**BIT-EXACT**) |
  | `M=65536 (valid=65536), D=2304` | `3.7238 ms` | `2.3318 ms` | **1.60x** | `max_q_diff=0, max_s_diff=0.0` (**BIT-EXACT**) |

## Estimated Full-Step Prefill Savings
- Part A: **~10–15 ms** (fusing 2x RMSNorm + 2x INT8 quant across all MLA layers)
- Part B: **~24.3 ms** (eliminating 80x 268 MB `Memcpy DtoD` in single-chunk FlashMLA prefill + `rotate_bf16` clone)
- Part C: **~25–42 ms** (accelerating 200x `swiglu_clamp_quant_kernel`, 119.77 ms baseline; required rebuilding `lightop` when integrated)
- **Combined TRA-88 estimate**: **~60–81 ms** saved across the profiled Prefill window.

## Caveats
- Part C modifies `lightop` C++/HIP source (`lightop.patch`); to activate in 8-GPU service, `lightop` needs to be rebuilt with `lightop.patch` applied (Parts A and B are pure Python and activate immediately upon applying `vllm-hcu.patch` and `adapter-das.patch`).
