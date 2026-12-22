# TRA-108-v3: DeepEP Low-Latency Single-Node IPC Fast Path (`HCU_DEEPEP_IPC_FAST`)

## 1. Executive Summary & Deliverables

Implemented `HCU_DEEPEP_IPC_FAST` (default **ON** for single-node IPC, kill switch `HCU_DEEPEP_IPC_FAST=0`) in `DeepEP` on top of `kernels/DeepEP@b3e225d` + `TRA-108-dbo`. On 1-GPU IPC loopback (`nmz30` `HCU[7]`, `BW1100` `gfx938`), the fast path cuts 40-layer `384e, topk=6, H=5120, cap=256` INT8 dispatch + BF16 combine HIP Graph execution by **62–76%** and single `combine` by **3.4x–5.4x**, with **bit-exact `0.0`** parity on both `dispatch` (after per-expert `src_info` slot-order sort) and `combine`:

- **40L Target (`return_recv_hook=True`)**:
  - `M=12`: `4.967 ms -> 1.193 ms` (`29.82 us/L`, **`-76.0%`**)
  - `M=24`: `4.626 ms -> 1.335 ms` (`33.38 us/L`, **`-71.1%`**, beats `<= 2.2 ms` target by `865 us`)
  - `M=30`: `4.780 ms -> 1.500 ms` (`37.51 us/L`, **`-68.6%`**, beats `<= 2.2 ms` target by `700 us`)
  - `M=48`: `5.196 ms -> 1.957 ms` (`48.92 us/L`, **`-62.3%`**, beats `<= 2.2 ms` target by `243 us`)
  - `M=96`: `7.119 ms -> 4.001 ms` (`100.03 us/L`, **`-43.8%`**)
  - `M=252`: `11.710 ms -> 7.460 ms` (`186.50 us/L`, **`-36.3%`**)
- **Single `combine` (`M=24`, `384e`, `H=5120`)**:
  - `hook=True`: `85.53 us -> 15.93 us` (`combine_send=9.88 us + combine_recv=6.05 us`, **`5.37x` faster**, well under `<= 25 us` target)
  - `hook=False`: `77.70 us -> 20.80 us` (**`3.74x` faster**)
- **Draft `5L` (`128e, BF16, topk=3, H=5120`)**:
  - `M=20`: `0.323 ms -> 0.162 ms` (`32.39 us/L`, **`-49.8%`**)
  - `M=25`: `0.323 ms -> 0.174 ms` (`34.86 us/L`, **`-46.1%`**)
  - `M=40`: `0.340 ms -> 0.190 ms` (`38.06 us/L`, **`-44.1%`**)

### Deliverable Artifacts (`.../workspace/issue/history/development/TRA-108-v3/`)
- `DeepEP.patch`: Combined patch cleanly applying against untouched `kernels/DeepEP@b3e225d` (`git apply --check` verified).
- `DeepEP_inc.patch`: Incremental patch cleanly applying on top of `TRA-108-dbo/DeepEP.patch` (`git apply --check` and byte-for-byte tree equivalence verified).
- `vllm-hcu.patch`: **Not emitted (not needed)** — verified `HcuCTLLPrepareAndFinalize`, `dspark_ll.py`, and patches `TRA-108-dbo`, `TRA-121`, `TRA-109-v3.1`, and `TRA-122` remain 100% compatible without any `vllm-hcu` wiring edits.
- `test_tra108_v3.py`: Gate 1–3 verification and benchmark suite.
- `gpu_bench.log`: Full real-GPU output log from `nmz30 HCU[7]`.
- `SUMMARY.md`: This report.

---

## 2. First-Principles Root Cause Decomposition (Baseline `TRA-108-dbo` ISA & Profiler Audit)

Disassembling the baseline `gfx938` code object (`kernels/DeepEP@b3e225d` + `TRA-108-dbo`, compiled with `ROCSHMEM_BACKEND=ipc`) explained why 1-GPU loopback `40L` took `~4.6–5.2 ms` (`dispatch ~37–41 us`, `combine ~85–94 us`):

1. **`ATTR_NO_INLINE` `rocshmem_get_p2p_ptr` ABI calls (`s_swappc_b64`)**:
   Every token transfer and every expert flag write called out-of-line `rocshmem_get_p2p_ptr` (360 instructions, 21 memory loads + 21 `s_waitcnt`s per call), defeating P2P pointer caching even when all peers live in `nvl_buffer_ptrs_gpu`.
2. **Dead RDMA / GDA fallback code inlined into LL kernels**:
   Legacy `dispatch<5120, 1, 0, 16>` (`2,602` insns) and `combine<false, 5120, 16, 16>` (`3,234` insns) compiled full RDMA/IBGDA/cmpswap machinery (`18 SGPR spills`, `2 VGPR spills`, `40 B` / `24 B` private scratch spills, `290 s_waitcnt`s in `combine`).
3. **32-wide warp macros (`UNROLLED_WARP_COPY_LL(7/8, ...)`) on 64-wide `gfx938` wavefronts**:
   `kLoopStride = 64 * 7 = 448 > 320` caused the unrolled vector copy loop to execute 0 times; `combine` fell back to `UNROLLED_WARP_COPY_LL(1)` with `syncwarp()` per 1024 B and `volatile sync_large_warp_counters[16]`.
4. **Sequential `combine_recv` reduction & low SM utilization**:
   Legacy `combine_recv` mapped 1 warp/token (`M < 64` left `64 - M` SMs idle) and serialized `for (i = 0..num_topk)` `ld_nc_global` (`glc slc`) + `s_waitcnt vmcnt(0)` + `ds_bpermute_b32`.
5. **Single-warp `next_clean` & double-read `dispatch`**:
   Legacy `dispatch` read `x` twice from HBM (`amax` then quantize), wrote local `rdma_x` staging buffer first, then read it back; and SM 0 cleaned `next_clean` with 1 warp plus 384 serialized uncached `atomic_clean_flag` decrements.

---

## 3. Architecture of `HCU_DEEPEP_IPC_FAST`

### Runtime Eligibility & Kill Switch (`csrc/deep_ep.hpp`, `csrc/deep_ep.cu`)
- In `Buffer::sync`, `is_all_ipc` is computed once after `nvl_buffer_ptrs_gpu` setup:
  `low_latency_mode && num_rdma_bytes > 0 && !enable_ll_layered_opt && !enable_combine_overlap && num_ranks <= NUM_MAX_NVL_PEERS && num_ranks <= layered_nvl_peers && nvl_buffer_ptrs_gpu != nullptr`, with `nvl_buffer_ptrs[r] != nullptr` for all `0 <= r < num_ranks` and `nvl_buffer_ptrs[rank] == rdma_buffer_ptr`.
- Per-launch runtime toggle `is_ipc_fast_enabled()` reads `std::getenv("HCU_DEEPEP_IPC_FAST")` (defaults **ON**; `"0"`, `"false"`, `"off"`, `"no"` disable cleanly even mid-run without re-cleaning).
- **Dispatch routing** (`dispatch_ipc_fast`): used when `is_all_ipc && is_ipc_fast_enabled() && quant_group_size == 0 && (quant_type == 0 || quant_type == 1) && num_topk <= 16 && (num_experts + num_device_sms - 1) / num_device_sms <= 64 && num_experts * 2 * sizeof(int) <= kLLGridBarrierSlotOffset`.
- **Combine routing** (`combine_ipc_fast`): used when `is_all_ipc && is_ipc_fast_enabled() && !use_logfmt && !zero_copy && num_topk <= 16`. Unsupported configurations (`quant_group_size=128`, `zero_copy=True`, `use_logfmt=True`, `enable_combine_overlap`, `enable_ll_layered_opt`, multi-node / non-IPC) fall through to existing paths untouched.

### Kernel Design (`csrc/kernels/internode_ll_ipc_fast.cuh`)
- **Precomputed P2P pointers in `__shared__`**: At kernel entry, `thread_id < num_ranks` computes `s_peer_recv_data[r]` / `s_peer_recv_count[r]` / `s_peer_recv_flag[r]` directly from `nvl_buffer_ptrs_gpu`, eliminating `rocshmem_get_p2p_ptr` ABI calls.
- **Single-pass `dispatch_send_ipc_fast_body`**:
  - CTA 0 cooperatively clears `next_clean` with vectorized `int4` stores (`ipc_fast_clean_next_buffer`), resets `next_global_atomic_counter` and `next_clean_done` (`&barrier_slots[2 + (buffer_idx ^ 1)]`), executes `__threadfence_system()`, and publishes `FINISHED_SUM_TAG`.
  - Input BF16 vectors are loaded once via `__ldg` into registers, reduced for `amax` in-CTA, quantized (`calculate_quant8bit_scales` INT8 or BF16 passthrough) into LDS staging `s_msg_int4`, and cooperatively P2P-written (`st_na_global`) across all active `num_topk` slots, followed by `__threadfence_system()`, per-expert `atomic_add_release_global`, `ld_acquire_global` completion check, and `st_release_sys_global(peer_count_ptr, -num_tokens_sent - 1)`.
- **`dispatch_recv_ipc_fast_body`**: All CTAs' warp groups copy received tokens from local `rdma_recv_x` (`ld_nc_global`) in parallel with unrolled 320-`int4` vector path for `H=5120` INT8.
- **Zero-scratch, barrier-free `combine` (`combine_send_ipc_fast_body` + `combine_recv_wait_and_reduce`)**:
  - `combine_send` CTA 0 clears `next_clean` + `next_barrier`/`next_clean_done`, calls `__threadfence_system()`, and sets `st_na_release(curr_clean_done, 1)`. All CTAs copy active expert outputs directly to peer `s_peer_recv_data[dst_rank]` via `ld_direct_global`/`st_na_global`, wait on `curr_clean_done` (`sm_id != 0`), issue `__threadfence_system()`, and publish `st_release_sys_global(flag_ptr, 1)`.
  - Legacy `dispatch`/`combine` and `clean_low_latency_buffer` (`csrc/kernels/internode_ll.cu`) also reset the `clean_done` slots (`reset_counters[0..3]` and `*(next_global_atomic_counter + 2) = 0`) so runtime toggling `HCU_DEEPEP_IPC_FAST=0 <-> 1` stays safe without re-cleaning.
  - `combine_recv_wait_and_reduce` templates `<bool kHasStats>` (moving `wall_clock64()` + `printf` out of the hot `kHasStats=false` kernel), eliminates the 96-byte `int4 vecs[6]` scratch spill by passing `int4` by value (`v_cvt_f32_bf16_sdwa` + `v_fmac_f32_e32` hardware BF16->FP32 FMAs), issues all `6` `ld_nc_global` loads concurrently, and parallelizes tokens across `global_warp_id` (`num_combined_tokens * kNumWarpChunks` warps). In the fast `!kHasStats` path, each warp polls only its token's `<= num_topk` `rdma_recv_flag[e]` bits in parallel via `ld_acquire_sys_global` + `syncwarp()` before reading `rdma_recv_x` (eliminating the `ipc_fast_grid_barrier` atomic bottleneck), and all CTAs drain their assigned `expert_begin .. expert_end` flags before `s_endpgm`.

---

## 4. Final `.so` ELF Metadata & `gfx938` ISA Synchronization Audit

Measured from `/tmp/tra108_v3_final_isa/final.co` extracted from `deep_ep/deep_ep_cpp.cpython-312-x86_64-linux-gnu.so` after the final edit (`llvm-readelf --notes` and `/opt/dtk/aillvm/bin/llvm-objdump -d --mcpu=gfx938`):

| Kernel (`H=5120`) | Threads | SMEM | Priv | SGPR (spill) | VGPR (spill) | Insns | `s_swappc` | Scratch ops | `cmpswap` | `buffer_wbinvl1_vol` | `global_atomic` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dispatch_send_ipc_fast` (`qt=1`) | 768 | 5712 | 0 | 65 (0) | 48 (0) | 1029 | 0 | 0 | 0 | 4 | 5 |
| `dispatch_recv_ipc_fast` (`qt=1`) | 768 | 512 | 0 | 48 (0) | 56 (0) | 757 | 0 | 0 | 0 | 2 | 1 |
| `dispatch_full_ipc_fast` (`qt=1`) | 768 | 6224 | 0 | 80 (0) | 56 (0) | 1757 | 0 | 0 | 0 | 10 | 7 |
| `combine_send_ipc_fast` | 768 | 128 | 0 | 46 (0) | 53 (0) | 790 | 0 | 0 | 0 | 4 | 0 |
| `combine_recv_ipc_fast` (`k=6, !stats`) | 512 | 0 | 0 | 47 (0) | 45 (0) | 460 | 0 | 0 | 0 | 4 | 0 |
| `combine_full_ipc_fast` (`k=6, !stats`) | 768 | 128 | 0 | 62 (0) | 55 (0) | 1209 | 0 | 0 | 0 | 8 | 0 |

All cross-rank synchronization preserves legacy DeepEP semantics:
- `__threadfence_system()` lowers to `s_waitcnt vmcnt(0) lgkmcnt(0)` + `buffer_wbinvl1_vol`.
- `ld_acquire_sys_global` lowers to `global_load_dword ... glc` + `s_waitcnt vmcnt(0)` + `buffer_wbinvl1_vol`.
- `st_release_sys_global` lowers to `s_waitcnt vmcnt(0)` + `flat_store_dword` preceded by CTA-wide `__threadfence_system()`.

---

## 5. Verification Results (`nmz30` `HCU[7]`, `gpu_bench.log`)

### Gate 1: Exact Numerical Parity (`test_tra108_v3.py --mode all`)
- **Stock container cross-check** (`/usr/local/lib/python3.12/site-packages/deep_ep/__init__.py`): `M=24, 384e, INT8+BF16, hook=True` -> dispatch **BIT-EXACT** (after per-expert `src_info` sort), combine **`max_abs = 0.0`**.
- **Target `384e, topk=6, INT8, H=5120`** (`HCU_DEEPEP_IPC_FAST=1` vs `=0`) for `M in [0, 1, 6, 12, 18, 24, 30, 42, 48, 96, 252]` and `return_recv_hook in {True, False}`: all 22 cases dispatch **BIT-EXACT**, combine **`max_abs = 0.0`**.
- **Draft `128e, topk=3, BF16, H=5120`** (`HcuCTLLPrepareAndFinalize` `quant_type=0` mode) for `M in [1, 15, 20, 25, 40]` and `return_recv_hook in {True, False}`: all 10 cases dispatch **BIT-EXACT**, combine **`max_abs = 0.0`**.
- **Generic `topk` & alternate `H`**: `topk in [1, 3, 6, 8, 16]` (`M=17`), `H in [2048, 7168]` (`M=12`), and `combine_wait_recv_cost_stats=non-None` (`kHasStats=True`, `M=24`) all dispatch **BIT-EXACT**, combine **`max_abs = 0.0`**. Fallback `quant_group_size=128` passed cleanly.

### Gate 2: Protocol, Clean, Alternation & `0 B` HIP Graph Replay
- **3-cycle `Target (384e, INT8, topk=6) <-> Draft (128e, BF16, topk=3)` alternation** without intermediate `clean_low_latency_buffer`: **PASS**.
- **Runtime `HCU_DEEPEP_IPC_FAST` `0 <-> 1` toggling** without re-cleaning: **PASS**.
- **HIP Graph 5-step varying-input replay** (`M=30`, `hook=True`, disjoint expert assignments): **`0 B` CUDA allocation per replay**, **`max_combine_diff = 0.0` vs eager `fast=0`**: **PASS**.

### Gate 3: 1-GPU Performance Benchmarks (`gpu_bench.log`)

#### 40-Layer Target HIP Graph (`384e, topk=6, cap=256, H=5120, INT8 dispatch, BF16 combine`)
| M | Baseline `hook=True` | `IPC_FAST=1` `hook=True` | Speedup / Saved | Baseline `hook=False` | `IPC_FAST=1` `hook=False` | Speedup / Saved |
|---:|---:|---:|---:|---:|---:|---:|
| 12 | 4.967 ms | **1.193 ms** (`29.82 us/L`) | **76.0%** (`4.16x`) | 4.239 ms | **1.360 ms** (`34.01 us/L`) | **67.9%** (`3.12x`) |
| 24 | 4.626 ms | **1.335 ms** (`33.38 us/L`) | **71.1%** (`3.47x`) | 4.346 ms | **1.513 ms** (`37.82 us/L`) | **65.2%** (`2.87x`) |
| 30 | 4.780 ms | **1.500 ms** (`37.51 us/L`) | **68.6%** (`3.19x`) | 4.508 ms | **1.663 ms** (`41.57 us/L`) | **63.1%** (`2.71x`) |
| 48 | 5.196 ms | **1.957 ms** (`48.92 us/L`) | **62.3%** (`2.66x`) | 4.883 ms | **1.993 ms** (`49.82 us/L`) | **59.2%** (`2.45x`) |
| 96 | 7.119 ms | **4.001 ms** (`100.03 us/L`) | **43.8%** (`1.78x`) | 6.905 ms | **4.192 ms** (`104.80 us/L`) | **39.3%** (`1.65x`) |
| 252 | 11.710 ms | **7.460 ms** (`186.50 us/L`) | **36.3%** (`1.57x`) | 11.337 ms | **7.576 ms** (`189.40 us/L`) | **33.2%** (`1.50x`) |

#### Single-Op Profiler Breakdown (`M=24, 30, 48`, 20 iters)
| M | Mode | `disp` (`send + recv`) | `comb` (`send + recv`) |
|---:|---|---:|---:|
| 24 | `fast=0 hook=True` | `37.21 us` | `85.53 us` |
| 24 | `fast=1 hook=True` | **`24.05 us`** (`14.55 + 9.50`) | **`15.93 us`** (`9.88 + 6.05`) |
| 24 | `fast=1 hook=False` | **`26.39 us`** (`full`) | **`20.80 us`** (`full`) |
| 30 | `fast=0 hook=True` | `39.97 us` | `89.88 us` |
| 30 | `fast=1 hook=True` | **`27.20 us`** (`15.13 + 12.07`) | **`19.06 us`** (`11.83 + 7.23`) |
| 30 | `fast=1 hook=False` | **`29.53 us`** (`full`) | **`24.22 us`** (`full`) |
| 48 | `fast=0 hook=True` | `40.83 us` | `93.71 us` |
| 48 | `fast=1 hook=True` | **`27.66 us`** (`16.23 + 11.43`) | **`27.60 us`** (`15.79 + 11.81`) |
| 48 | `fast=1 hook=False` | **`30.49 us`** (`full`) | **`28.98 us`** (`full`) |

#### 5-Layer Draft HIP Graph (`128e, topk=3, cap=256, H=5120, BF16 dispatch + combine`)
- `M=20`: `hook=True 0.323 ms -> 0.162 ms (32.39 us/L)` | `hook=False 0.296 ms -> 0.182 ms (36.38 us/L)`
- `M=25`: `hook=True 0.323 ms -> 0.174 ms (34.86 us/L)` | `hook=False 0.302 ms -> 0.197 ms (39.45 us/L)`
- `M=40`: `hook=True 0.340 ms -> 0.190 ms (38.06 us/L)` | `hook=False 0.320 ms -> 0.214 ms (42.71 us/L)`

#### `TRA-108-dbo` Regression Check (`test_tra108_dbo.py --gpu`)
- Ran `TRA-108-dbo/test_tra108_dbo.py --gpu` against `TRA-108-v3` `DeepEP`:
  - **Passed**: Suite 1 (CPU contract), Part A (`pinned_noclean 40L M=48 = 1.912 ms`, `384e <-> 128e` 3-cycle zero-clean, Part A.2 `zero_copy=False` vs `True` `L1_diff=0.0`), Part B.1 (Engram staging), Part B.2 (all 10 eager 2-ubatch DBO parities `M=12..252` `exact_diff=0.0`), and Part B.3 (2-ubatch DBO HIP Graph 5-step replay `worst_h_diff=0.0`: `M=48` `1u=2.171 ms` vs `2.461 ms` baseline, `2u=4.264 ms` vs `4.861 ms` baseline).
  - **Failed equally in both `fast=1` and `fast=0`**: Part B.4 (`test_gpu_part_b_dual_stream_overlap_model`, a synthetic dual-stream `clock64` wait microbench that does not invoke `DeepEP`, failed identically with `overlap=24.291 ms` under `fast=1` and `24.289 ms` under `fast=0` vs `serial ~6.05–6.08 ms`).

---

## 6. 1-GPU vs 8-GPU Honest Scope Boundary

**Verified directly on 1 GPU (`nmz30 HCU[7]`, `world_size=1, rank=0`)**:
- `Buffer::sync` `is_all_ipc` detection (`nvl_buffer_ptrs[0] == rdma_buffer_ptr`), `hipDeviceMallocUncached` 4-slot `barrier_slots[0..3]` ping-pong, and runtime `HCU_DEEPEP_IPC_FAST=0 <-> 1` toggling.
- Single-node kernel instruction generation (`0` spills, `0` private scratch, `0` `s_swappc_b64`), hardware `__threadfence_system()` (`buffer_wbinvl1_vol`), `ld_acquire_sys_global`, `st_release_sys_global`, and `global_atomic_add` emission.
- Bit-exact loopback numerical parity (`disp=BIT-EXACT` sorted by `src_info`, `combine max_abs=0.0`) across `M=0..252`, `H in {2048, 5120, 7168}`, `topk in {1, 3, 6, 8, 16}`, `return_recv_hook in {True, False}`, `384e <-> 128e` 3-cycle alternation without `clean_low_latency_buffer`, `0 B` HIP Graph varying-input replay, and `TRA-108-dbo` 2-ubatch DBO integration.

**Not physically exercised on 1 GPU (requires 8-GPU `nmz10` validation before promotion)**:
- True inter-GPU XGMI/P2P write latency (`nvl_buffer_ptrs[peer_rank]` targeting 7 remote GPUs rather than local loopback) and multi-rank peer skew during `dispatch_recv` / `combine_recv` polling.
- Cross-rank stress on `next_clean` / `curr_clean_done` / `rdma_recv_flag` visibility across 8 concurrent DCUs under asynchronous `return_recv_hook=True` DBO overlap.
- Multi-rank `M * num_ranks` slot pressure and end-to-end 8-GPU `m2_full` decode TTFT/TPOT measurement (`cand_tra121_109v31_112v3`).
