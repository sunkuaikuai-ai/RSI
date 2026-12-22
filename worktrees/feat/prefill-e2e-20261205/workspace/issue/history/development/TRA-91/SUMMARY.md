# TRA-91 Summary — Token-Tiled InvRoPE / Fused FP4 Forward RoPE / 16B Vectorized Page Gather & Scatter (No FlashMLA Changes)

**STATUS: READY_FOR_8GPU**

## Frozen Patch (`git apply --check` PASS against clean main worktree repo)
- `vllm-hcu.patch` (481 lines, base `3dceb58`)
- `adapter-das` and `lightop`: unmodified (0 changes; FlashMLA untouched).
- Test suite: `test_tra91.py` (executed on `nmz30` GPU 6, `BW1100 / gfx938`, container `vllm_033_1126_laibao`, isolated build dir `TRA-91/build`).

## Per-Part Summary & Real GPU Verification

### Part 1 — Token-Tiled Vectorized `deepseek_v4_inv_rope_kernel`
- **Root Cause**: Baseline trace showed `400 calls, 49.185 ms` (`200x fuse_cosine=False` in PCP Q RoPE `24.855 ms` + `200x fuse_cosine=True` in inverse RoPE `24.330 ms`). The baseline kernel assigned 1 warp (32 lanes) per `(token, head)`, redundantly loading `positions[token]` 64x and `cos_sin_cache[pos, 0:64]` 64x per token, performing 2x 16-bit loads/stores per lane and integer division per warp.
- **Changes**: Added `deepseek_v4_inv_rope_token_tiled_kernel<PosT, FuseCosine>` in `hcu_vllm_das/csrc/inverse_rope.cu` (1 block = 256 threads = 8 sub-warps of 32 lanes per token; loads `pos` once, loads `cos`/`sin` once per sub-warp and reuses across `num_heads/8` heads; 32-bit packed `uint32_t` BF16 pair loads/stores; exact `fmaf` / non-FMA parity for both modes).
- **GPU Parity & Microbench (`nmz30` GPU 6)**:
  | Shape `[T, H, D]` | Mode | Baseline | Token-Tiled | Speedup | Parity |
  |---|---|---:|---:|---:|---|
  | `[4096, 64, 512]` | `fuse_cosine=True` | `0.2459 ms` | `0.0652 ms` | **3.77x** | **BIT-EXACT PASS** |
  | `[4096, 64, 512]` | `fuse_cosine=False` | `0.2458 ms` | `0.0657 ms` | **3.74x** | **BIT-EXACT PASS** |
  | `[6656, 64, 512]` | `fuse_cosine=True` | `0.3979 ms` | `0.1057 ms` | **3.76x** | **BIT-EXACT PASS** |
  | `[6656, 64, 512]` | `fuse_cosine=False` | `0.3978 ms` | `0.1123 ms` | **3.54x** | **BIT-EXACT PASS** |
  | `[16384, 64, 512]` | `fuse_cosine=True` | `0.9754 ms` | `0.2418 ms` | **4.03x** | **BIT-EXACT PASS** |
  | `[16384, 64, 512]` | `fuse_cosine=False` | `0.9752 ms` | `0.2707 ms` | **3.60x** | **BIT-EXACT PASS** |
  | `[65536, 64, 512]` | `fuse_cosine=True` | `3.8934 ms` | `0.9937 ms` | **3.92x** | **BIT-EXACT PASS** |
  | `[65536, 64, 512]` | `fuse_cosine=False` | `3.8926 ms` | `1.0044 ms` | **3.88x** | **BIT-EXACT PASS** |

### Part 2 — Fused Forward GPT-J RoPE HIP Kernel (`fp4_indexer_lightop.rotate_bf16`)
- **Root Cause**: `rotate_bf16` ran 6+ unfused PyTorch ops (`index_select` / `vectorized_gather_kernel`, `.float()`, `q.clone()`, `torch.stack`, `.flatten`, `.bfloat16()`, strided copy), taking `1.015 ms` per 4K call.
- **Changes**: Added `deepseek_v4_fwd_rope_bf16_kernel` in `inverse_rope.cu` (fuses verbatim `[0:64]` copy + GPT-J forward RoPE on `[64:128]` into one token-tiled vectorized kernel) and wired it into `fp4_indexer_lightop.rotate_bf16` (toggle `HCU_FP4_INDEXER_FUSED_ROPE=1` default ON).
- **GPU Parity & Microbench (`nmz30` GPU 6)**:
  | Shape `[T, H, D]` | Unfused PyTorch | Fused HIP | Speedup | Parity |
  |---|---:|---:|---:|---|
  | `[4096, 64, 128]` | `1.0152 ms` | `0.0886 ms` | **11.46x** | **BIT-EXACT** (`max_diff=0.00e+00`) |
  | `[16384, 64, 128]` | `3.8554 ms` | `0.3248 ms` | **11.87x** | **BIT-EXACT** (`max_diff=0.00e+00`) |
  | `[65536, 64, 128]` | `15.2900 ms` | `1.2700 ms` | **12.04x** | **BIT-EXACT** (`max_diff=0.00e+00`) |

### Part 3 — 16-Byte Vectorized (`uint4`) Row Gather/Scatter (`dsa_cache_layer_split._broadcast_pages`)
- **Root Cause**: Baseline trace showed `157 calls, 13.646 ms` in `at::native::index_copy_kernel_impl<OpaqueType<1>>` (1 byte per element!) inside `dsa_cache_layer_split.py:_broadcast_pages` because `raw_pages` and `wire` are `torch.uint8`.
- **Changes**: Added `row_gather_u128_kernel` and `row_scatter_u128_kernel` (1 block = 256 threads per row, 16-byte `uint4` coalesced loads/stores) in `inverse_rope.cu` and wired them into `dsa_cache_layer_split._broadcast_pages` (toggle `HCU_DSA_BROADCAST_VECTORIZED_COPY=1` default ON, with automatic fallback for unaligned sizes).
- **GPU Parity & Microbench (`nmz30` GPU 6)**:
  | Cache Layout | Gather (`index_select` -> `u128`) | Scatter (`index_copy_` -> `u128`) | Parity |
  |---|---|---|---|
  | FP4 Indexer (`4352B`, 256 pages) | `0.0051 -> 0.0048 ms` (**1.07x**) | `0.0151 -> 0.0048 ms` (**3.12x**) | **BIT-EXACT PASS** |
  | SWA / KV (`32KB`, 256 pages) | `0.0164 -> 0.0166 ms` (`0.99x`) | `0.1057 -> 0.0171 ms` (**6.17x**) | **BIT-EXACT PASS** |
  | Compressed KV (`64KB`, 512 pages) | `0.0627 -> 0.0553 ms` (**1.13x**) | `0.4044 -> 0.0564 ms` (**7.18x**) | **BIT-EXACT PASS** |

## Estimated Full-Step Prefill Savings
- Part 1 (`InvRoPE` + `PCP Q RoPE`, 400 calls, 49.185 ms baseline): **~36.5 ms** saved (~3.7x–4.0x speedup)
- Part 2 (`rotate_bf16`, 40 calls): **~2–4 ms** saved (~11.5x–12.0x speedup)
- Part 3 (`_broadcast_pages` scatter/gather, 157 calls, 13.65 ms baseline): **~10.5 ms** saved (~3.1x–7.2x scatter speedup)
- **Combined TRA-91 estimate**: **~49–51 ms** saved across the profiled Prefill window (no FlashMLA changes, JIT-compiled automatically via `inverse_rope_hcu.py`).

## Caveats
- Stacking note with TRA-88: both `TRA-88/vllm-hcu.patch` and `TRA-91/vllm-hcu.patch` edit `fp4_indexer_lightop.py:rotate_bf16`. When applying both patches together, keep TRA-91's fused HIP `rotate_bf16` (11.5x–12.0x faster and non-mutating, superseding TRA-88's `inplace=True` clone fix; drop the `inplace=True` kwarg in `fp4_indexer.py` if stacking).
- `inverse_rope_hcu.py` JIT-compiles `csrc/inverse_rope.cpp` + `csrc/inverse_rope.cu` on first load into a content-hashed `TORCH_EXTENSIONS_DIR` cache (~20s one-time compile, cached thereafter).
