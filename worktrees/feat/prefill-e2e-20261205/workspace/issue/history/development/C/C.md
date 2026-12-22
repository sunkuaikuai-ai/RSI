# C · Page-local compressed KV gather

C is based on vLLM-HCU `8334fd0ca66dcc6946d31086bc07717a169bbba5`, Adapter `6a1648f1389a5aeb3ca8bf8886215ccccdb494ba` and the Core reader at `5afd48292984d91cf35057e231e4986bd792a284`. [C.patch](C.patch) changes only `hcu_vllm_das.dsv41.kv_gather`. [candidate.json](candidate.json) contains the RSI module sources and witness names. It starts with an empty accepted transaction list for the stated base.

## Baseline evidence

The live-service artifact `ifb/p/test_prof_p/20261205_005143_K2h2KS/torch_profiler/` captured five worker steps during the 65,536-token, 58,880-cached-token diagnostic batch. The profiler stopped dispatch at the five-step limit. The separate 4K and 64K unprofiled baseline requests in `issue/history/rps-baseline-20261205_020656/A/` both completed 64/64 with 0% and 89.84375% hits respectively. The saved profiler batch covers the 64K high-hit workload, so 4K reachability is derived from dispatch code.

[trace-gather-evidence.json](trace-gather-evidence.json) joins CPU launch and GPU kernel events by correlation ID on each rank. It groups launches by Python call path and worker step. Stock compressed launches at the large grids are listed below. Rank 0 separately spent 3.545 ms in 200 stock SWA launches and about 47.706 ms in 42 existing tiled compressed launches. The summed GPU durations describe recorded kernel work.

| Rank | Stock compressed launches at 4,096 or 8,192 workers/request | GPU kernel sum (ms) |
| ---: | ---: | ---: |
| 0 | 114 | 208.462 |
| 1 | 114 | 202.151 |
| 2 | 74 | 111.711 |
| 3 | 74 | 110.912 |
| 4 | 54 | 65.518 |
| 5 | 54 | 65.221 |
| 6 | 54 | 64.952 |
| 7 | 54 | 64.465 |

Core `_forward_prefill` supplies `gather_lens=None`, `offset=0`, `use_fnuz=False` and a length hint for its compressed gather. A zero-hit 4K request fails the existing cached-prefix guard and can take C when its compressed length and storage meet the guard. Large high-hit stock launches are visible on every rank. On rank 0 they occur in execution steps 2–4, with no cached-prefix tiled launches in those steps. Across ranks 0–7, all observed calls into the existing tiled helper launched that kernel. C gives that helper first refusal and then checks the stock compressed gather geometry. It also retains the SWA dispatcher and existing LayerSplit page planning.

## Work removed and precision

The stock kernel performs one dependent block-table lookup per live token. Each candidate tile stays inside a single page and reads its block ID once for up to 16 rows. The explicit FP8 and UE8M0 masks omit the 64 overlapped tail bytes and scale pad byte per live row. Logical cache bytes read per row go from 648 to 583. For example, for a 65,536-row compressed input and 959 rows of workspace headroom, the grid goes from 8,192 to 4,156 CTAs per request. These are source-level work counts. Throughput is pending live A/B.

The fast path guards the 584-byte record, OCP format, supported device, aligned cache and contiguous output/table/lengths. The GPU code preserves the `float8e4nv` bitcast, `exp2(UE8M0 - 127)`, FP32 multiply, BF16 conversion and direct 64-value BF16 tail copy. Both physical page and output addressing use 64-bit offsets. Empty tiles skip the block table, and partial tiles mask both cache reads and output writes. Grid width uses the workspace and page table capacities, so a short scheduling hint cannot truncate the gather.

## Verification and witnesses

- `git diff --check`, reverse patch applicability, and Python compilation passed. The two source snapshots match the C checkout before and after the patch.
- The local RSI stage and apply used the existing installed `@wraps` closure with both a stand-in Triton runtime and upstream Triton 3.9.0. Both targets staged with zero findings and retained the closure cells `active_prefill_pages`, `module` and `original`. The stand-in covered 4K, 64K fallback, the existing tiled path, and stock fallback for unsupported inputs. Real Triton accepted the added JIT object's clean source and attached its launch hook. Undo restored the exact original closure code object and removed the added JIT object and hook.
- CPU execution of both kernel bodies matched 1,408 live rows and 720,896 BF16 values bit for bit. It covered page sizes 16/32/64/128, padded page strides, physical byte offsets above 8 GiB, empty and partial tiles, randomized FP8/scale/tail bytes, and sentinel output beyond each live extent.
- Upstream Triton 3.9.0 compiled the two serving page sizes for `gfx950`. That compiler lacks `gfx938`. Vendor compilation, actual GPU execution, RPS, and HumanEval remain unverified here.
- Require positive hits for `_launch_page_tiled_prefill_gather` and `_page_tiled_prefill_gather_kernel` under `hcu_vllm_das.dsv41.kv_gather` on ranks 0–7 in each workload. RSI's line-qualified keys are `hcu_vllm_das.dsv41.kv_gather:_launch_page_tiled_prefill_gather:76` and `hcu_vllm_das.dsv41.kv_gather:_page_tiled_prefill_gather_kernel:38`. The stand-in launch recorded both keys and the per-kernel `@launch` entry. Actual eight-rank counts require the serving run.
