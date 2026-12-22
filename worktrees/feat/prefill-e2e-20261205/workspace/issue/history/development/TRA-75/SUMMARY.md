# TRA-75: Compressed KV Dequant (`_gather_fp8_rows` -> LightOp Sparse TopK / Paged Dequant)

**STATUS: READY_FOR_8GPU**

## Summary
Integrated LightOp's `dsv4_dequantize_sparse_topk_out` (with deferred compressed+SWA flush after `combine_topk_swa_indices`) and `dsv4_dequantize_k_cache_paged_out` (single-seq C1 fallback) into the DSV4.1 prefill attention path in `vllm-hcu`, with bit-exact BF16 parity (`parity_max_diff = 0.0`), zero host sync, and size-gated thresholds tuned on real `gfx938` hardware.

## Frozen Patches
- `vllm-hcu.patch` (verified `git -C <main>/vllm-hcu apply --check` PASS, base `3dceb58`):
  - `adapter_extension/src/hcu_vllm_das/dsv41/sparse_kv_dequant.py` (new, 282 lines): runtime op detection, gfx936/gfx938 device check, exact layout/stride/dtype/int32-bound guards, non-recompiling Triton `_build_full_ids_kernel` (runtime `N, M, PITCH, MAX_LEN`), `try_sparse_dequant_compressed`, and `try_paged_dequant_compressed`.
  - `adapter_extension/src/hcu_vllm_das/dsv41/prefill_workspace.py`: defers compressed KV dequant + SWA gather in both `try_prepared_prefill` (with selector-keyed buffer reuse) and non-prepared `layer_split_prefill` until `combine_topk_swa_indices` returns `(combined_indices, combined_lens)`, then executes `try_sparse_dequant_compressed` before flushing SWA (falling back cleanly to baseline if ineligible or `N > Q * topk`).
  - `adapter_extension/src/hcu_vllm_das/dsv41/kv_gather.py`: adds `try_paged_dequant_compressed` before Triton `_gather_fp8_rows` for single-sequence `page_size in (2, 64, 256)` when `N >= 32768`.
- `adapter-das`: unmodified.
- `lightop`: unmodified (uses preinstalled `lightop 0.6.0+dtk2610.torch2130.2611251602.g7a03fa`).

## Environment Variables
- `VLLM_HCU_DSV41_SPARSE_KV_DEQUANT` (default `1`): master switch for sparse-TopK compressed KV dequant.
- `VLLM_HCU_DSV41_SPARSE_KV_MIN_ROWS` (default `24576`): minimum logical rows `N` to enter `dsv4_dequantize_sparse_topk_out` (below this, 1-kernel Triton `_gather_fp8_rows` is faster than 4-kernel sparse dequant).
- `VLLM_HCU_DSV41_PAGED_KV_DEQUANT` (default `1`): enables `dsv4_dequantize_k_cache_paged_out` for `page_size in (2, 64, 256)` single-seq fallback.
- `VLLM_HCU_DSV41_PAGED_KV_MIN_ROWS` (default `32768`): minimum logical rows `N` for `dsv4_dequantize_k_cache_paged_out`.

## Real Single-GPU Verification (`nmz30` GPU 7, `gfx938`, container `vllm_033_1126_laibao`)
Test script: `test_tra75.py` + `pytest tests/vllm033/test_dsa_prefill_pages.py -k test_prepared_kv_reuses_only_same_table_and_lengths` (1 passed).

### Parity
- **Bit-exact BF16 (`parity_max_diff = 0.0`, `int16` view equal)** across all shapes: 4K zero-hit, threshold sweep (2K/4K/8K/16K, p=32 & p=64), 64K high-hit C2 (`p=32`), 64K high-hit C1 (`p=64`), 10-seq 64K ragged C2 with `padding=32` and live SWA indices `< N`, short (`N=17`), ragged with empty seq (`[1024, 0, 733]`).
- All guard tests pass (`N > Q * topk`, env toggles `0`/`1`, wrong dtype/shape).

### Microbench Latency (median GPU event ms, baseline = Triton `_gather_fp8_rows`)
| Workload | `p` | `N` | `Q` | Baseline (ms) | `paged_out` (ms) | `sparse 5%` | `sparse 12.5%` | `sparse 25%` | `sparse 50%` | `sparse 100%` | Default Path |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `4k_zero_hit_c2` | 32 | 2,048 | 512 | 0.0232 | N/A | - | - | - | - | 0.0638 (0.36x) | Baseline Triton (`N < 24576`) |
| `sweep_p32_n16384` | 32 | 16,384 | 832 | 0.0521 | N/A | - | 0.0550 (0.95x) | 0.0550 (0.95x) | 0.0594 (0.88x) | 0.0690 (0.76x) | Baseline Triton (`N < 24576`) |
| `64k_high_hit_c2` | 32 | 32,768 | 832 | 0.0955 | N/A | **0.0545 (1.75x)** | **0.0550 (1.74x)** | **0.0547 (1.75x)** | **0.0643 (1.49x)** | **0.0837 (1.14x)** | `sparse_topk_out` |
| `64k_high_hit_paged` | 64 | 65,536 | 832 | 0.1826 | **0.1811 (1.01x)** | **0.0544 (3.36x)** | **0.0546 (3.34x)** | **0.0602 (3.03x)** | **0.0946 (1.93x)** | **0.1311 (1.39x)** | `sparse_topk_out` (or `paged_out` if `N > Q*k`) |
| `64k_stock_ragged_c2_with_swa` | 32 | 332,288 | 4096 | 0.8749 | N/A | **0.1170 (7.48x)** | **0.1497 (5.84x)** | **0.2102 (4.16x)** | **0.3347 (2.61x)** | **0.5760 (1.52x)** | `sparse_topk_out` |

## Key Technical Notes & Caveats
- `dsv4_dequantize_k_cache_paged_out` only supports `page_size in (2, 64, 256)` (rejects C2 `page_size=32`). `dsv4_dequantize_sparse_topk_out` supports all positive page sizes (including 32 and 64) and is faster than both Triton and `paged_out` for `N >= 24576` even at 100% active rows.
- `dequantize_selected_wave_kernel` inside `dsv4_dequantize_sparse_topk_out` does not guard `token_ids[row] < 0`; filling inactive/SWA slots in `full_ids` with `0` (in-bounds physical token 0) and flushing SWA gather *after* sparse compressed dequant guarantees memory safety and exact SWA overwrite on multi-request chunks (`B > 1`).
- In `try_prepared_prefill`, sparse-populated buffers are only cached in `source.buffers` when `_selector_context` is active and keyed by `(dense_key, combined_indices.data_ptr(), combined_lens.data_ptr())` with tensor references retained, preventing cross-index-source stale reads.
