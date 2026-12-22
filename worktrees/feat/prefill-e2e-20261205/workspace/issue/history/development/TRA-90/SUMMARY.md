# TRA-90: Prefill `adaptive_topk_kernel` / Indexer TopK Optimization

**STATUS: READY_FOR_8GPU**

## Summary
Eliminated full-matrix `[rows, width]` FP32 score staging (`_topk_native_scores` / `_topk_live_scores`, ~2.15 GB HBM traffic per 64K call) and `torch.topk` fallbacks on Prefill TopK by calling LightOp's `topk_transform_ragged_v2` directly on FP32 logits with a lightweight 1-kernel Triton post-filter (`-inf` masking, ascending short-row ordering, deterministic smaller-index tie breaking, and wide `k_in=1024 -> 512` selection for `width > 32768`).

## Frozen Patches
- `vllm-hcu.patch` (verified `git -C <main>/vllm-hcu apply --check` PASS, base `3dceb58`, also conflict-free with `TRA-75/vllm-hcu.patch`):
  - `adapter_extension/src/hcu_vllm_das/dsv41/prefill_topk_lightop.py` (new, 159 lines): `try_lightop_prefill_topk` using `lightop.fuse_topk_transform.topk_transform_ragged_v2` directly on logits (`k in (256, 512, 1024, 2048)`), wide-1024 mode (`k_in=1024 -> k_out=512` for `width >= 32769`), and `_finalize_prefill_topk_kernel` (handles `-inf -> -1`, `len <= k` ascending sort, signed-zero collapse, and deterministic smaller-index tie breaking).
  - `adapter_extension/src/hcu_vllm_das/fp4_indexer_lightop.py`: routes both `bank is not None` (after candidate write or `mask_decode_candidates`) and `bank is None` prefill TopK calls through `try_lightop_prefill_topk` with clean fallback to `select_wide_prefill_topk` / `_select`.
  - `vllm_hcu/v1/attention/ops/rocm_aiter_mla_sparse.py`: accelerates `_torch_sparse_mla_topk` via `try_lightop_prefill_topk` before `masked_fill` + `torch.topk`.
- `adapter-das`: unmodified.
- `lightop`: unmodified (uses preinstalled `lightop 0.6.0+dtk2610.torch2130.2611251602.g7a03fa`).

## Environment Variables
- `VLLM_HCU_DSV41_FAST_PREFILL_TOPK` (default `1`): master switch; set `0` to restore exact baseline TopK path.
- `VLLM_HCU_DSV41_FAST_PREFILL_TOPK_WIDE_1024` (default `1`): selects `k_in=1024 -> k_out=512` when `k == 512` and `width >= 32769` (on `gfx938`, `adaptive_topk_kernel<1024>` is 22–35% faster than `<512>` at `width=65536`); set `0` to force `k_in=512`.

## Real Single-GPU Verification (`nmz30` GPU 7, `gfx938`, container `vllm_033_1126_laibao`)
Test script: `test_tra90.py` (`TRA90_ALL_PASS`).

### Parity (all 7 suites + guard tests PASS)
- `ragged_nonzero_starts` `(64, 4096)`, `k=512` (`len == 0`, `len < k`, `len == k`, `len > k`, non-zero `row_starts`): exact score multiset & exact short-row ascending order.
- `heavy_ties_and_signed_zeros` `(32, 8192)`, `k=512` (integer ties + `+0.0`/`-0.0`): PASS.
- `neg_inf_masks` `(16, 4096)`, `k=512` (all `-inf`, `< k` finite, 50% masked): PASS.
- `wide_64k_k512_wide1024` & `wide_64k_k512_direct512` `(16, 65536)`, `k=512`: PASS.
- `wide_64k_k1024` `(16, 65536)`, `k=1024` & `wide_64k_k2048` `(16, 65536)`, `k=2048`: PASS.
- `guards_and_env_toggle`: `VLLM_HCU_DSV41_FAST_PREFILL_TOPK=0`, FP16 input, unsupported `k=128` all return `False` cleanly.

### Microbench Latency (median GPU event ms)
| Workload | Shape `(rows, width)` | `len` | `k` | `torch.topk` (ms) | `select_topk_unbounded` / `wide_prefill_topk` (ms) | `select_topk_bounded` (ms) | Candidate `try_lightop_prefill_topk` (ms) | Speedup vs Baseline |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `4k_zero_hit` | `(4096, 4096)` | 2048 | 512 | 1.2315 | 0.9687 (unbounded) | 0.7637 | **0.6551** | **1.88x** vs torch, **1.48x** vs unbounded, **1.17x** vs bounded |
| `32k_c2` | `(4096, 32768)` | 32768 | 512 | 8.3520 | 3.2116 (unbounded) | 2.5454 | **1.8734** | **4.46x** vs torch, **1.71x** vs unbounded, **1.36x** vs bounded |
| `64k_high_hit_q4096` | `(4096, 65536)` | 65536 | 512 | 10.8525 | 5.8079 (`wide_prefill_topk`) | 5.5447 | **3.3260** | **3.26x** vs torch, **1.75x** vs wide, **1.67x** vs bounded |
| `64k_high_hit_q1024` | `(1024, 65536)` | 65536 | 512 | 2.9576 | 1.6149 (`wide_prefill_topk`) | 1.5326 | **0.9376** | **3.15x** vs torch, **1.72x** vs wide, **1.63x** vs bounded |
| `64k_k1024` | `(4096, 65536)` | 65536 | 1024 | 10.9998 | - | - | **3.2947** | **3.34x** vs torch |
| `64k_k2048` | `(4096, 65536)` | 65536 | 2048 | 11.4550 | - | - | **5.4127** | **2.12x** vs torch |

## Key Technical Notes & Caveats
- `topk_transform_ragged_v2` excludes NaNs by contract (unlike `torch.topk` which ranks NaNs highest); FP4 prefill logits from `fp8_fp4_mqa_logits` + `-inf` candidate masks are NaN-free under normal execution.
- `topk_transform_512` with `SGL_USE_LIGHTOP_TOPK_BACKAND=2` (`vgpr_select_512`) is even faster on 64K (`2.736 ms` at `(4096, 65536)`) but requires a process-wide env var before first call and regresses 4K (`2.900 ms` vs `0.517 ms`); `topk_transform_ragged_v2` (`k_in=1024 -> 512` for wide, `k_in=512` for `<=32K`) works out-of-the-box without changing `SGL_USE_LIGHTOP_TOPK_BACKAND` and wins across every shape from 4K to 64K.
