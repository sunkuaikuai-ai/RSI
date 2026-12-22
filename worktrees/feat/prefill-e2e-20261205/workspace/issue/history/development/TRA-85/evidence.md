# TRA-85 offline gate

**NO-GO for RSI.** In the pinned nmz30 archive, the union of named non-page Worker preparation before attention metadata overlaps GPU idle by **8.166–9.879 ms** across 32 rank-step observations of 32K work and **6.197–6.246 ms** across eight observations of the 6,656-token step. This assigns the entire observed overlap of several required operations to the budget. An implementation would recover only its own contribution. The withdrawn page-plan overlay saved 0.312–0.328 ms in prior 64K host fixtures. [Eight-rank summary](step-start-summary.log) · [Withdrawn manifest](page-plan-historical.json)

## What 23.24 ms measures

The queue assigns 23.24 ms to CPU preparation in the first 27 ms. The archive reproduces a large idle interval under that window definition without reproducing 23.24 ms as an attributable CPU duration. The calculation starts at the Worker thread’s `execute_context_*` marker, clips all recorded kernels, copies and memsets on every local stream to 27 ms, and subtracts their interval union. On the original rank-0 `context_6(32768)` step, this gives 18.663 ms of device idle, or 18.962 ms with kernels alone. The original rank-0 6,656-token step gives 24.054 ms of device idle. On nmz30, 32K rank-step values range from 20.130 to 25.945 ms. Host frame overlap with device idle identifies where the time is exposed. It does not measure how much end-to-end latency eliminating the frame would save. [Original and pinned rank-0 audit](step-start-rank0.json) · [Eight-rank audit](step-start-all-ranks.json)

## Where preparation is exposed

The table gives host wall time and the part overlapping local device idle, across the 32 nmz30 rank-step observations. Nested ranges share the same time and cannot be added.

| Operation | Host wall, ms | Idle overlap, ms |
|---|---:|---:|
| `dsa_prefill_pages.py:93` main/index request slices, page ID validation, sorted unions | 2.447–3.176 | 2.447–3.176 |
| `dsa_prefill_pages.py:112` SWA page ranges and replay halo | 0.580–0.641 | 0.580–0.641 |
| `dsa_prefill_runner.py:64` two uploads of packed immutable page lists | 0.523–1.162 | 0.481–1.112 |
| `model_runner.py:1215` new request and token state admission | 1.912–2.912 | 1.794–2.798 |
| `block_table.py:146` and `buffer_utils.py:260` fuse staged block writes, pack and upload `int32` contents, launch the scatter | 2.168–2.255 | 2.125–2.218 |
| `model_runner.py:1388` input preparation, including `pcp_manager.py:468` partition | 3.356–4.027 | 3.151–3.811 |
| `pcp_manager.py:468` rank segments, restore/gather indices, write mask, query offsets and mappings | 2.427–2.995 | 2.297–2.857 |
| `torch_utils.py:702` pinned host staging and async copy dispatch, nested in the paths above | 2.417–2.543 | 2.284–2.417 |
| `model_state.py:325` attention metadata and replay preparation | 11.091–14.069 | 5.878–12.914 |

The 14 H2D copies total 0.280–0.310 ms per 32K rank-step. The audit saw zero D2H and zero HIP runtime synchronization events in the selected windows. `aten::item` totals at most 0.142 ms of host wall time. Attention metadata includes several required consumers. On the 6,656-token step, `_build_attn_metadata` takes up to 9.153 ms, `_prepare_replay_batch` up to 3.975 ms, individual SWA builders up to 2.310 ms, and `_link_pcp_chunks` up to 1.899 ms. On 32K steps, the first full SWA collective starts 1.274–3.748 ms apart across ranks and finishes 0.040–0.044 ms after the last rank starts. The prior TRA-81 audit gives 0.110–0.124 ms for its three targeted gathers after the last rank starts. That timing leaves no basis to count the collective wait as independent CPU savings. [Frame timings and correlation IDs](step-start-all-ranks.json) · [TRA-81 collective audit](../TRA-81/trace-summary.json)

## Scope and decision

The nmz30 trace predates the retained TRA-80 transaction. The source check compares Core `ac16089b56c7` against its parent and Plugin `947c66a38e6e` against `8f64168`. The measured `execute_model`, request, PCP layout, partition, staged-write and page/replay functions match. TRA-80 changes post-forward sampling and DSpark projection. Source equality establishes the path comparison. The archive supplies timing under its own capture conditions. The older archive has up to 12.003 ms across the combined non-page group, spread across several functions. [Retained source and workload checks](retained-source-and-contract.log) · [TRA-80 retained source](../../rps-nmz30-TRA-80-formal-20261206_142038-VCqSm7Yp/retained-source-binding.json)

The attack premise was that one removable host operation accounts for at least 10 ms of the step-start idle on the fixed workloads. The page pass, PCP partition and staging measurements each fall below that bar. The larger metadata frame combines builders, replay and collective arrivals. Removing the entire frame would discard inputs consumed by the forward. The pinned trace is 64K warm. The 6,656-token step is its uncached suffix. The archived no-profiler A2 request output confirms both fixed contracts, each 64/64 at c16 with one output token, and with 0 of 4,096 or 58,880 of 65,536 tokens cached. The A2 archive supplies no 4K per-operation timings. The CPU page fixture also uses a synthetic 60,032-token prefix for its 64K c6 case. There is no single measured 10 ms path with both data contracts and a safe live replacement. [Archived contract checks](retained-source-and-contract.log) · [CPU fixture](check_candidate.py)

- **R / TRA-74** reuses LayerSplit attention selectors across layers during forward. Accepted in `9186342` after 4K +0.31%, 64K +2.56% and HumanEval 157/164. [R result](../../rps-R-20261205_091850-xrtwp076/result.json)
- **TRA-80** compacts sampled hidden rows and projects DSpark context rank-locally after forward. Retained after 4K +2.54%, 64K +21.68% and HumanEval 157/164 in its formal pair. [TRA-80 result](../../rps-nmz30-TRA-80-formal-20261206_142038-VCqSm7Yp/result.json)
- **TRA-79** covered two inter-step RPC changes. Empty draft-token RPC removal lost 21.42% and 14.63% and was undone. Core-only prompt `int32` packing changed 4K by −0.42% and 64K by +1.52% versus the mean of the two A arms and was reverted. Both operate outside the Worker `execute_context_*` timing window. [Empty draft RPC result](../../rps-nmz16-TRA79-20261205_214636-nx2WDynU/result.json) · [Packing result](../../rps-nmz30-TRA-79-int32-formal-20261206_154046-RR24v8db/result.json)

Offline trace parsing completed with exit 0. The rank-0 device unions and all named host frames matched the independent parser pass. An initial supplemental pass timed out and a Python 3.8 invocation hit `bytes.removesuffix`. The two-pass audit completed with Python 3.11. [Trace script](audit_step_start.py) · [Successful run log](step-start-all-ranks.log) · [Initial timeout](step-start-ranks1-7.log) · [Python 3.8 log](step-start-python38.log)
