# TRA-82 AA on the retained nmz30 service

The manifests target `nmz30:1659` with stock AB gather and committed `txn-a6cf8a0d`. The source binding is Core `ac16089b56c7b870d45c377adedb673c2342ae77` on installed `vllm 0.33.0+dtk2610.torch2130.2611101131.g7364da`, Plugin `947c66a38e6e539961da3640e49b04ba48da2dae`, Adapter `6a1648f1389a5aeb3ca8bf8886215ccccdb494ba` and DeepEP source `70d2b2301fe2832745870bfd180dc30112652bdf`. The manifest records the RSI base hashes, source blobs, candidate files and patch SHA-256. The runtime checks the loaded DeepEP wrapper and native extension SHA-256. [Retained source binding](../../../rps-nmz30-TRA-80-formal-20261206_142038-VCqSm7Yp/retained-source-binding.json) · [Exact native review](../exact-native-numeric.md)

## Generate and inspect

From `workspace`.

```bash
scope="$PWD/issue/history/development/TRA-82/TRA-82-rsi-AA"
python3.11 -B "$scope/build.py" both
python3.11 -B "$scope/check_offline.py"
```

The parent can bind the existing shadow supervisor's run directory using the following generator call. It writes the plan and manifests into `sources/shadow`. The run directory must be writable by the service worker and be visible at the same path inside its container.

```bash
python3.11 -B "$scope/build.py" shadow --shadow-dir "$run_dir" --output-dir "$run_dir/sources"
```

- Install `sources/shadow/rsi-plan.json` through the parent shadow supervisor. The existing TRA-78 client phase hook drives `workload.phase` using `4k`, `64k` and `idle`. `reject-rank7-once` requests an extra stock-only vote per phase. The shadow spends at most two fused shots per phase, each on the first eligible layer of a distinct scheduler batch. `shadow-rank<N>.jsonl` contains `rank`, `pid`, `phase`, `batch`, `ordinal`, `rows`, `receive_rows`, `slot_limit`, `nvl_bytes` and `status`. A `compared` row has `changed`, `bf16_equal`, two full-output SHA-256 hashes and the first differing BF16 word pair when present. A `stock_vote` has `changed=null` and a local reason when one is available. Group by `(phase, batch, ordinal)` and match all eight PIDs and ranks against the same service. Shadow witness is `hcu_vllm_das.moe.ct_w4a8_prepare:_tra82_compare`.
- Once the parent has accepted the eight-rank shadow receipts and verified restoration, copy [the formal manifest](generated/formal/candidate.json) into the parent's formal run directory as `candidate.json`. Invoke the existing `run.py "$formal_run_dir" compare` with the pinned service identity and baseline files. The formal witness is `hcu_vllm_das.moe.ct_w4a8_prepare:_tra82_fused` for each rank of both workloads. The manifest uses the parent runner's optional 64K confirmation at `[5.6, 6.6]` and 3% noise, GPU fault observation, and the HumanEval threshold of 156/164. The reviewable Plugin diff is [candidate.patch](generated/formal/candidate.patch).

## Admission and execution

- The runner scopes the existing shared fixed-capacity scheduler step. PCP's pre-partition request metadata identifies pure main-model prefill. Fixed sender INT8 dispatch carries its fresh six-item handle and E config through metadata to GEMM2. The admissible path requires 52 local experts, 416 physical experts, six routes, hidden size 5120, gfx938 and 24 E channels. The gate rejects replay, graph capture and nonmatching provider, handle, shape, device, dtype, stride, alignment or memory overlap. No conversions or temporary GPU buffers are used to make a rejected operand fit.
- All peers reach one ordered pre-combine MIN reduction on the existing EP8 CPU group at the paired fixed-HT call. The vote includes the scheduler batch, layer ordinal, phase and native NVL byte extent. The native capacity comes from a non-owning NVL view. Each rank checks `sender_rows <= min(26214, actual_nvl_bytes // (8 * 5120 * 2))` and the separate 24-channel ring extent. Equal native extents imply equal peer slot strides. The recovered dispatch writes original sender indices into the live rank-prefix segment, and the fixed scatter writes inverse indices for every valid local route. This is why local sender bounds, made uniform by the vote, cover all peers' remote slot accesses. Any failed vote keeps the existing stock path. An armed handle with missing or mismatched payload is a transaction fault.
- Shadow schedules stock AB combine first. Its receiver waits for stock before cloning the only mutable handle member, `send_head`, into dead AB workspace. Cached notify only rewrites negative head values to negative values. The other five handle tensors stay read-only. Fused uses the same NVL transport and its own cloned head, with same-stream ordering and the native peer barriers between uses. Fused writes into disjoint existing AB workspace and the receiver waits before comparing all BF16 bytes and copying the stock result. Formal uses the original fresh handle, skips AB only after admission, and writes the fused result into existing AB workspace. The producer context and all operands remain live through the completion wait and output copy. Core's inherited async entry point still hands its receiver back to the normal shared-expert schedule.

The parent live shadow `txn-1845fb2d` produced two exact eight-rank comparisons per phase and one forced all-stock vote per phase, then restored the service to `txn-a6cf8a0d`. The later gate adds actual NVL extent agreement to the same reduction. That addition passed offline simulation with one discrepant rank. The live shadow's sampled comparisons covered ordinal 0 and actual 4,096 sender rows per rank. Formal performance and model accuracy are separate run results. [Shadow result](TRA-82-AA-shadow-nmz30-20261206_145938-2OONivVe/shadow-result.json) · [Fault observation](TRA-82-AA-shadow-nmz30-20261206_145938-2OONivVe/diagnostic-gpu-observation.json) · [Offline receipt](offline-check.json)
