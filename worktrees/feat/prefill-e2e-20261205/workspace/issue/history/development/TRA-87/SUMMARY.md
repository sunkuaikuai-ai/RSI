# TRA-87 Summary — Pure `vllm-hcu` MoE Intra-Layer TBO-lite (1-buf + 24 SM)

**STATUS: READY_FOR_8GPU**

## Design
Pure `vllm-hcu` (zero vLLM Core / DeepEP / DeepGEMM / FlashMLA edits) 2-microbatch MoE overlap inside the HCU CT W4A8 DeepEP HT path:

```
comm_stream (dedicated, 1-buf, 24 SM):
  [wait ev_entry] -> [Dispatch u0] -> [Dispatch u1] -> [wait ev_moe0] -> [Combine u0] -> [wait ev_moe1] -> [Combine u1]
compute_stream (caller stream, 40 free CUs on 64-CU gfx938):
  [split u0/u1] -> [wait ev_disp0] -> [MoE u0] -> [wait ev_disp1] -> [MoE u1] -> [shared_experts] -> [wait ev_comb0/1]
```

### Key Safety & Correctness Invariants
1. **Single DeepEP buffer (`1-buf`, 0 extra DeepEP VRAM)**: All 4 DeepEP ops (`Dispatch u0 -> Dispatch u1 -> Combine u0 -> Combine u1`) execute strictly sequentially on a single dedicated per-device `comm_stream`, preventing concurrent buffer access while overlapping `Dispatch(u1) || MoE(u0)`, `Combine(u0) || MoE(u1)`, and `Combine(u1) || shared_experts`.
2. **24-SM DeepEP Config (`tbo_sms_override`)**: Overrides `_pcp8_prefill_configs(device, num_nvl_bytes, num_sms)` from `48 SM` (`24` channels) to `24 SM` (`12` channels, configurable via `VLLM_HCU_PREFILL_MOE_TBO_SMS`), matching the Stage-1 hardware sweet spot (`521.07 ms` single-batch 48 SM -> `492.72 ms` 1-buf 24 SM overlap, `+28.35 ms` / `+29.0 ms` net on 40L standalone MoE). Single-batch fallback remains at `48 SM`.
3. **No handle clobbering**: `HcuCTHTPrepareAndFinalize.prepare_tbo(...)` and `finalize_tbo(...)` pass explicit `(handle0, handle1)` local variables rather than overwriting `self.handles[0]`.
4. **No workspace aliasing race**: `_run_experts_standalone_out` allocates standalone `fused_out0` / `fused_out1` tensors independent of `current_workspace_manager()` (`workspace13`/`workspace2` are only touched sequentially on `compute_stream`), with `record_stream` on every cross-stream tensor.
5. **No `FaultAddress 0` buffer overflow & rank-consistent gating**:
   - `_half_batch_capacity(batch_capacity, ep_size, fixed_receive_tokens) = min(fixed_receive_tokens, batch_capacity, (batch_capacity + 1) // 2 + ep_size)` covers worst-case half-batch receives across all EP ranks even for odd local token counts (e.g. `32768` on EP8 -> `16392`).
   - Gating checks `batch_capacity >= min_tokens * ep_size` (rank-identical across all 8 PCP8/EP8 ranks) to eliminate any risk of collective divergence.
   - Cleanly falls back to the single-batch 48-SM path when disabled, below threshold, in LL/decode, during CUDA graph capture, during dummy/profile/replay runs, or when Core DBO is enabled.

## Environment Variables
- `VLLM_HCU_PREFILL_MOE_TBO`: `"0"` (default, opt-in) or `"1"` (enable TBO-lite)
- `VLLM_HCU_PREFILL_MOE_TBO_MIN_TOKENS`: `"2048"` (default, minimum tokens/rank)
- `VLLM_HCU_PREFILL_MOE_TBO_SMS`: `"24"` (default, DeepEP SM count for TBO-lite)

## Verification (`test_tra87_vllm_hcu.py` on `nmz30` GPU 5, `vllm_033_1126_laibao`, BW1100 HIP 7.2.26365)
- **Patch check**:
  - `git -C <main_vllm-hcu> apply --check TRA-87/vllm-hcu.patch` -> **PASS** (`3 files, +469/-8 lines`).
  - Combined `git -C <main_vllm-hcu> apply --check TRA-84/vllm-hcu.patch TRA-87/vllm-hcu.patch` -> **PASS** (disjoint, zero conflicts).
- **Real `deep_ep` SM configs**: `_pcp8_prefill_configs(..., 48)` -> `24` channels; `_pcp8_prefill_configs(..., 24)` -> `12` channels; `_half_batch_capacity(32768, 8, 32768) == 16392`, `_half_batch_capacity(4097, 8, 32768) == 2057`.
- **Real W4A8 HIPC MoE parity** (`deepgemm.m_grouped_w4a8_gemm_nt_contiguous_hipc` + `lightop` clamp-quant + `scatter_fixed_int8` + `deepgemm_unpermute_and_reduce`):
  - `M=4096`: **`max_diff == 0.0`** (bit-for-bit identical BF16 output), all 4 comm ops on 1 dedicated `comm_stream != compute_stream`.
  - `M=4097` (odd token count): **`max_diff == 0.0`**, all 4 comm ops on 1 dedicated `comm_stream != compute_stream`.
- **Concurrent 2-stream stress / overlap test** (simulated comm kernels on `comm_stream` concurrent with real W4A8 HIPC MoE on `compute_stream`): **`max_diff == 0.0`**, zero runtime errors, zero OOM.
- **Gating checks** (`TBO=0`, below `MIN_TOKENS`, missing fixed capacity): **PASS**.
- **Caveat**: Single-rank loopback cannot measure real 8-GPU NVL intranode overlap; 8-GPU EP8 hardware speedup (`~15–22 ms` net on MoE-only TBO-lite, backed by Stage-1 `ep8_bench_1buf.json` `521.07 -> 492.72 ms` at 24 SM / 1-buf) is ready for 8-GPU A/B validation with `VLLM_HCU_PREFILL_MOE_TBO=1`.

## Artifacts
- Patch: `workspace/issue/history/development/TRA-87/vllm-hcu.patch`
- Test script: `workspace/issue/history/development/TRA-87/test_tra87_vllm_hcu.py`
