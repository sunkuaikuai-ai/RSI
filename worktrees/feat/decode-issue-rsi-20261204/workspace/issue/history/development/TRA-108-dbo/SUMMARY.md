# TRA-108 Phase 2 Summary (DeepEP Pinned Layout + V2 Decode DBO)

## What Changes

Two isolated patches address optimization points #14 and #15 for DeepSeek-V4.1 CT W4A8 Decode (`DeepGEMM + DeepEP LL`, no MegaMoE, no single-batch LL-SBO) on top of `vllm-hcu@a4e56b4` and `kernels/DeepEP@b3e225d`.

1. **Part A (`DeepEP.patch` + `dspark_ll.py`)** eliminates both in-graph `clean_low_latency_buffer<256>` barriers (target `231.8 us` + draft `89.6 us` = `321.4 us` on 8-GPU `nmz10` trace) and eliminates `80-160` per-call `torch::zeros({1})` `hipMemsetAsync` graph nodes in legacy LL `dispatch`/`combine`. It also fixes the `deep_ep.cu:2172` contiguity assertion bug for `zero_copy=True` and documents why `zero_copy=False` remains the right choice for single-node IPC + DeepGEMM.
2. **Part B (`vllm-hcu.patch`)** adds opt-in V2 microbatching (`HCU_DSV41_DECODE_DBO=1` with `--enable-dbo`) for admitted TP1/DP>1/EP/PCP1/DCP1/PP1 DSV4.1 CT W4A8 Decode FULL graphs so the alternate microbatch hides serial `DeepEP combine` wait (`3.601 ms` in `nmz10` trace), while leaving `HCU_DSV41_LL_SHARED_OVERLAP=aux` untouched when DBO is off.

## Part A Root Causes and Fixes

### 1. Eliminating `clean_low_latency_buffer` (`0.322 ms` trace cost)

- **Root cause (verified from source)**. `clean_low_latency_buffer<256>` (`csrc/kernels/internode_ll.cu:179-212`) runs two full-rank `internode::shmem_device_barrier_all()` calls around zeroing 3 KB (target) or 1 KB (draft) of signaling flags. It was required at every target and draft graph entry only because `LowLatencyLayout` (`csrc/config.hpp:206-275`) sized `buffers[0]`/`buffers[1]` offsets and `num_clean_int` from the call's `num_experts` (`384` vs `128`), so draft `buffers[0]` data overlapped target `buffers[0]` signaling `[1024..3072)` and draft `buffers[1]` landed inside dirty target `buffers[0]` data.
- **Additional upstream race fixed (verified from source)**. `clean_low_latency_buffer<256>` lacked `__syncthreads()` after the pre-clean `shmem_device_barrier_all()` and before the post-clean `shmem_device_barrier_all()`, allowing warps 1..3 to write zeros before thread 0 left the pre-barrier or after thread 0 entered the post-barrier.
- **Fix**. Added `layout_num_experts` to `LowLatencyLayout` and `Buffer.set_low_latency_layout_num_experts(384)`. `SharedIPCManager.get_handle` (`dspark_ll.py`, gated by `HCU_DSV41_LL_PINNED_LAYOUT=1`, default on) pins `layout_num_experts=384` and runs `clean_low_latency_buffer` once at startup. Every target (`80` flips in 1-ubatch, `160` flips in 2-ubatch DBO) and draft (`10` flips) pass executes an even number of ping-pong flips, returning `low_latency_buffer_idx` to `0` with all `384` `buffers[0]` signaling slots already zeroed by the last op's `next_clean` warp. `clean_at_entry` becomes a zero-overhead no-op in both target and draft graphs.
- **Eliminated per-call counter memsets**. Legacy `low_latency_dispatch` and `low_latency_combine` (`csrc/deep_ep.cu:1928, 2203`) allocated `torch::zeros({1})` for `global_atomic_counter` on every call (`80-160` `hipMemsetAsync` nodes per target graph). Replaced with two ping-pong `int` slots at the end of the 32 MiB uncached `workspace` (`NUM_WORKSPACE_BYTES - 128`), cleared in-kernel by the preceding op's `next_clean` warp and by startup `clean_low_latency_buffer`.

### 2. Audit of `zero_copy=True` and Strided Writeback

- **Root cause (verified from source)**. In `internode_ll.cu:916-918`, when `dst_p2p_ptr != 0` (all 8 ranks in single-node `ROCSHMEM_BACKEND=ipc`), `zero_copy=False` already copies directly from `fused_out` (`x_int4`) into the peer's `dst_p2p_ptr`, bypassing `rdma_send_x` completely. Setting `zero_copy=True` does not skip any copy on single-node IPC.
- **Layout incompatibility (verified from source)**. `get_next_low_latency_combine_buffer()` returns a non-contiguous tensor with row stride `5200` BF16 elements (160-byte LogFMT metadata tail in `config.hpp:227`) instead of `5120`. Unpatched `deep_ep.cu:2172` crashed on `zero_copy=True` with `EP_HOST_ASSERT(x.is_contiguous())`, and `deepgemm`'s `m_grouped_w4a8_gemm_nt_masked_hipc` (`m_grouped_w4a8_gemm_nt_masked_hipc.cu:1538`) requires a contiguous output tensor.
- **Fix and decision**. Fixed `deep_ep.cu:2172` (`zero_copy or x.is_contiguous()`) so RDMA callers can use `zero_copy=True` safely. Kept `zero_copy=False` for single-node IPC because copying contiguous `fused_out` into strided `zc_buf` adds `~1.83 ms` per combine (`copy+zc` in `gpu_bench.log`), and modifying DeepGEMM to write strided uncached rocSHMEM rows would risk GEMM2 epilogue regression for only `0-28 us` combine delta at `M=12..252` (measured below).

## Part B Blockers Resolved for V2 Decode DBO

All eight blockers are bridged cleanly inside `vllm-hcu` behind `HCU_DSV41_DECODE_DBO=1` (zero Core `vllm` edits, zero behavioral change when unset).

| # | Blocker | File and Location | Resolution |
|---|---|---|---|
| 1 | Engram hard-rejected under `use_ubatching` | Core `vllm/config/vllm.py` `_resolve_and_verify_engram_config` | Admitted in `dsv41_decode_dbo.py` for strict DSV4.1 CT W4A8 Decode topology (`dp_shared_memory=True`) |
| 2 | V2 DBO feature gate rejects DSpark, multimodal-declared V4.1, SWA+MLA hybrid | Core `vllm/config/vllm.py` `_get_dbo_unsupported_features` | Filters only those three reasons for admitted DSV4.1 Decode; LoRA, PP, PCP, DCP, PIECEWISE, and non-DSpark stay rejected |
| 3 | `merge_ubatch_outputs` crashes on nested `list[Tensor]` aux hidden states | Core `vllm/v1/worker/gpu/ubatch_utils.py:278` | `merge_ubatch_outputs_nested` concatenates both `hidden_states` and each `aux_hidden_states[k]` |
| 4 | Odd-request decode buckets (`18, 30, 42` at `Q=6`) split a request mid-query and `slice_model_inputs` drops `lookback_token_ids` | Core `vllm/v1/worker/gpu/ubatch_utils.py:49, 241, 505` | `create_request_aligned_ubatch_slices` aligns split to `ceil(num_reqs/2) * Q` (`12+6`, `18+12`, `24+18`); `begin_capturable_run` + `slice_model_inputs` slice `lookback_token_ids` by `request_slice` |
| 5 | `Engram.staged_rows` and `_prefetch_done` are single-slot and overwritten by ubatch 1 before ubatch 0 reaches layers 1 and 14 | Core `vllm/models/deepseek_v41/common/engram.py:1665-1726` | `bind_engram_ubatch_staging` (called in `models/v41_pcp.py`) allocates 2 per-ubatch staging buffers and CUDA events indexed by `dbo_current_ubatch_id()`, failing closed on `EngramBatch` |
| 6 | `dspark_backend._validate` delegates to `dspark_agrs.draft_config`, which forbids `enable_dbo` | `vllm-hcu` `dspark_backend.py:38` | Admits shared LL draft when `p.enable_dbo and dbo_bridge_enabled()`; AG-RS still forbids DBO |
| 7 | `clean_at_entry` firing on ubatch 1 entry wipes `buffers[0]` while ubatch 0 layer 0 dispatch is in flight | `vllm-hcu` `dspark_ll.py:101-122` | Eliminated on pinned layout; on unpatched DeepEP fallback, skips `clean_at_entry` when `dbo_enabled() and dbo_current_ubatch_id() != 0` |
| 8 | `reset_before_dispatch` incompatible with DBO and `topk_ids` dtype/contiguity for DeepEP C++ | `vllm-hcu` `moe/ct_w4a8_prepare.py:256-266, 331-336` | Fails closed on `reset_before_dispatch` under DBO; ensures contiguous `int64` `topk_ids` and contiguous `topk_weights` |

Core components verified safe under DBO without patches. `WorkspaceManager` (per-ubatch slots), `SharedExperts` (`_output[dbo_current_ubatch_id()]` via `MK_INTERNAL_OVERLAPPED`), `HcuCTLLPrepareAndFinalize.handles[dbo_current_ubatch_id()]`, `DeepseekV41ModelState.prepare_attn(ubatch_idx=...)`, `rms_int8_scope` (`ContextVar`), `DeepEPLLAll2AllManager.max_sms_used() == 0`, `DFlashSpeculator.propose()`, and `ct_w4a8_overlap.py` (automatically skips single-ubatch `aux`/`dispatch` overlap when `dbo_enabled()` is true).

## Measured Single-GPU Results (`nmz30 HCU[7]`, BW1100 `gfx938`)

All measurements below come directly from `gpu_bench.log` inside `vllm_033_1126_laibao` (`ROCSHMEM_BACKEND=ipc`, `GPU_MAX_HW_QUEUES=3`, `HIP_GRAPH_ACCUMULATE_DISPATCH=0`, `world_size=1`, `capacity=256`, `hidden=5120`, `384e` target / `128e` draft).

### Part A (Measured)

- **Zero-clean alternating parity**. 3 cycles of 40L Target (`384e`, INT8, `topk=6`, `M=48/96/252`) alternating with 5L Draft (`128e`, BF16, `topk=3`, `M=40/80/210`) with zero in-graph `clean_low_latency_buffer` calls passed with `max_target_err=0.015625` (1 BF16 ULP), `max_draft_err=0.000000`, `final_idx=0`.
- **Zero-clean HIP Graph replay**. Alternating 40L Target (`M=48`) + 5L Draft (`M=40`) HIP Graphs captured and replayed 5 steps with varying inputs, zero in-graph cleans, and zero counter memsets, passing exact L1 parity on every step.
- **`clean_low_latency_buffer` standalone (1-rank IPC, `384e`)**. `11.47 us/call` (Draft 5L graph `0.345 ms -> 0.333 ms`, `-12 us`; Target 40L pure-EP graph `5.142 ms -> 5.097 ms`, `-45 us`). On 8-GPU `nmz10`, dual `shmem_device_barrier_all()` plus rank arrival skew measured `231.8 + 89.6 = 321.4 us` in trace (inferred saving on 8-GPU: `~0.32 ms/step`).
- **`zero_copy=True` (strided `5200`) vs `zero_copy=False` (contiguous `5120`) on 1-rank IPC**. Bit-exact parity (`L1_diff=0.0`) across all `M`.

| `M` | `zero_copy=False` | `zero_copy=True` (pre-copied) | `copy + zero_copy=True` | `L1_diff` |
|---:|---:|---:|---:|---:|
| 12 | `84.35 us` | `85.02 us` | `1923.87 us` | `0.0` |
| 48 | `88.47 us` | `88.72 us` | `1930.10 us` | `0.0` |
| 96 | `97.71 us` | `97.70 us` | `1938.01 us` | `0.0` |
| 192 | `139.79 us` | `118.43 us` | `1954.80 us` | `0.0` |
| 252 | `132.98 us` | `124.01 us` | `1961.39 us` | `0.0` |

### Part B (Measured)

- **Engram per-ubatch staging isolation**. Unpatched `Engram` corrupted `u0` (`11.0 -> 37.0`); `bind_engram_ubatch_staging` achieved bit-exact parity (`u0=11.0/12.0`, `u1=37.0/38.0`).
- **Non-regression at `M=6` + TRA-108 Phase 1 suite**. `HCU_DSV41_LL_SHARED_OVERLAP=dispatch` and `aux` matched `off` with `max_abs_diff=0.0`. Full `TRA-108/test_tra108.py --cuda` passed (`8/8` offline tests + `20 buckets x 6 modes x 3 replays` HIP Graph mock).
- **Eager 2-ubatch DBO + real `FusedMoEKernel` + `HcuCTLLPrepareAndFinalize` + compiled `DeepEP` (`384e`)**. Passed across all 10 decode buckets `M in [12, 18, 24, 30, 42, 48, 96, 144, 192, 252]` with bit-exact `exact_diff=0.0` and `aux_exact=0.0` against sliced single-ubatch reference (`vs_full_cos >= 0.9999958`), `buf_idx=0`, and verified exact 56-event cooperative interleaving (`u0_attn_L0 -> u0_disp_send -> u1_attn_L0 -> u0_disp_recv -> u1_disp_send -> u0_moe_gemm -> u0_comb_send_enter -> u1_disp_recv -> u0_shared_in_mk -> u1_moe_gemm -> u1_comb_send_enter -> u0_comb_recv -> u1_shared_in_mk -> ... -> u1_comb_recv`).
- **2-ubatch Cooperative-Coroutine HIP Graph capture and 5-step varying-input replay**. Passed at `M in [18, 48, 96, 252]` with `worst_h_diff=0.000000`, `worst_aux_diff=0.000000`, and `buf_idx=0`. On 1-GPU loopback (zero remote peer wait to hide, 384 local experts on 1 GPU), 2-ubatch launch overhead makes `2u_graph > 1u_graph` (`4.852 ms` vs `2.459 ms` at `M=48`; `5.981 ms` vs `3.728 ms` at `M=252`).
- **Synthetic 40L dual-stream HIP Graph overlap check (`Part B.4`)**. Modeled 40L 1-WG latency-bound wait `3.526 ms`; 1-ubatch serial `6.016 ms` vs 2-ubatch overlapped `5.841 ms` (`+0.175 ms` hidden; cross-stream `hipStreamWaitEvent` adds `~25 us`/sync when using two streams, whereas real `DeepEP LL` with `return_recv_hook=True` stays on `compute_stream` with zero cross-stream event barriers).

## Honest Scope Boundary (Proven on Single-GPU vs Needs 8-GPU `nmz10`)

- **Proven on `nmz30 HCU[7]` (`world_size=1`)**.
  - Pinned-layout DeepEP C++/HIP compilation, `384e <-> 128e` alternation parity, zero in-graph `clean_low_latency_buffer`, zero per-call `global_atomic_counter` memsets, and `zero_copy=True` contiguity fix.
  - All 8 V2 DBO adapter blockers (`VllmConfig` gates, `dspark_backend`, nested aux merge, request-aligned splits + `lookback_token_ids`, Engram per-ubatch staging, `dspark_ll` guard, `ct_w4a8_prepare` guards).
  - Real `UBatchContext` + `FusedMoEKernel` + `HcuCTLLPrepareAndFinalize` + compiled `DeepEP` 2-ubatch cooperative-coroutine eager and HIP Graph capture/replay bit-exact parity (`0.000000` diff) across `M=12..252`.
  - Zero regression to `TRA-108` Phase 1 (`HCU_DSV41_LL_SHARED_OVERLAP=aux` and `dispatch`).
- **Requires 8-GPU `nmz10` multi-rank IPC verification (NOT proven on 1 GPU)**.
  - Real 8-rank `ROCSHMEM` dual-buffer (`buffers[0]`/`buffers[1]`) cross-rank happens-before timing under 2-ubatch DBO without deadlock or timeout (source-verified via `u1_disp_send` cleaning `buf0` before releasing `FINISHED_SUM_TAG` -> peer's `u1_disp_recv` -> peer's `u0_combine_send`).
  - Real 8-rank `clean_low_latency_buffer` elimination saving `~0.322 ms/step` (`231.8 + 89.6 us` in trace).
  - Real 8-rank `DeepEP combine` hiding (targeting a large share of `3.601 ms` serial combine wait at `M >= 48/96`), net crossover threshold (`--dbo-decode-token-threshold 48` vs `96` vs `144`), and end-to-end TPS/MBU impact.
  - Full 164-item HumanEval / decode accuracy check under 8-GPU DBO + Engram + DSpark.

## Exact 8-GPU `nmz10` Verification Flags

1. Apply `DeepEP.patch` to `kernels/DeepEP@b3e225d`, rebuild with `DEEPEP_GPU_TARGET=gfx938 bash build.sh rocshmem`, and install the built wheel into the serving container.
2. Apply `vllm-hcu.patch` to `vllm-hcu@a4e56b4`.
3. **A/B Step 1 (Part A only, safe baseline + `TRA-108 aux`)**. Keep existing `serve_d.sh` flags plus:
   ```bash
   export HCU_DSV41_LL_PINNED_LAYOUT=1
   export HCU_DSV41_LL_SHARED_OVERLAP=aux
   export HCU_DSV41_DECODE_DBO=0
   ```
   Verify `clean_low_latency_buffer` disappears from torch profiler trace (`-0.322 ms`) and `acc_d` passes.
4. **A/B Step 2 (Part A + Part B DBO)**. Add to `serve_d.sh` (`VLLM_USE_V2_MODEL_RUNNER=1`, `GPU_MAX_HW_QUEUES=3`, `HIP_GRAPH_ACCUMULATE_DISPATCH=0`, `ROCSHMEM_BACKEND=ipc`):
   ```bash
   export HCU_DSV41_LL_PINNED_LAYOUT=1
   export HCU_DSV41_DECODE_DBO=1
   export HCU_DSV41_LL_SHARED_OVERLAP=aux   # stays active for buckets below dbo threshold (e.g. M < 48)
   ```
   Pass CLI flags to `vllm serve`:
   ```bash
   --enable-dbo --dbo-decode-token-threshold 48
   ```
   Sweep `--dbo-decode-token-threshold` across `48`, `96`, and `144` under `bench_d` / `prof_d` to find the optimal crossover bucket, then run `acc_d` for full accuracy verification.
   Emergency rollback for Part A or Part B independently: set `HCU_DSV41_LL_PINNED_LAYOUT=0` and/or `HCU_DSV41_DECODE_DBO=0` (and omit `--enable-dbo`).

## Deliverables

- `DeepEP.patch`: applies cleanly to `kernels/DeepEP@b3e225d` (`6 files, +109/-29`).
- `vllm-hcu.patch`: applies cleanly to `vllm-hcu@a4e56b4` (`6 files, +470/-4`).
- `test_tra108_dbo.py`: CPU contract + real-GPU (`nmz30 HCU[7]`) parity, HIP Graph replay, and microbench suite.
- `gpu_bench.log`: full real-GPU run output (`ALL TRA-108 PHASE 2 TESTS PASSED!`).
- `SUMMARY.md`: this summary.
