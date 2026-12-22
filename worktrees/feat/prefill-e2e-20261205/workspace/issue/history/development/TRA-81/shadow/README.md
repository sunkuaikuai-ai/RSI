# TRA-81 bounded metadata shadow

Ready for the parent’s `nmz30` equality diagnostic after the existing identity and RSI base checks. The diagnostic runs the original gathers and returns their original metadata on every step. It compares any candidate tensor only on the first two matching scheduler steps per phase. Two full-batch SWA position gathers and one ring-key gather are compared on each checked rank. Both compact replay SWA calls continue along their original path. [Offline shadow receipt](offline-check.json) · [Formal CPU replay](../offline-check.json)

## Parent driver integration

Reuse the `shadow-tra82` install, drain, client, proof, undo, and fingerprint lifecycle. Build a runtime copy with the same `workload.phase` path the client hook receives. The tool emits `candidate.json` for `run.candidate_plan` and `rsi-plan.json` with inline sources. The checked-in generated files bind to their own directory as a reproducibility example.

```bash
tra81=issue/history/development/TRA-81
python3 -B "$tra81/shadow/build.py" \
    --output "$run_dir/sources/shadow" --phase-file "$run_dir/workload.phase"
```

- Run the existing phase hook with `4k`, `64k`, and `idle`. Fixed client shapes are zero-hit 4,096 tokens, seed 43, and warm 65,536 tokens with 58,880 cached and a 6,656-token suffix, seed 42. Both use c16, 64 requests, and one output token. Each shadow step has at least one request with the expected full prompt length, scheduled extent and actual device start cursor. Preserve the client usage and completion checks. [Retained fixed client](../../../rps-nmz30-TRA-80-formal-20261206_142038-VCqSm7Yp/B/client.sh)
- Worker receipts are `shadow-rank<N>.jsonl` next to `workload.phase`. Common fields are `rank`, `pid`, `phase`, `shot`, `batch`, `kind`, `ordinal`, `scheduled_tokens`, `prompt_tokens`, `host_start_positions`, `start_positions`, `padded_rows`, `status`, `equal`, `stock_sha256`, `candidate_sha256`, and `first_difference`. For `swa_positions`, both hashes are keyed by `positions`, with `padding_rows` and `padding_zero`. For `ring_keys`, hashes are keyed by `packed_keys`, `ring_write_slots`, and `prev_row_indices`. Ring rows also include `ring_capacity`, `ring_key_count`, `valid_ring_keys`, `ring_write_count`, and `unique_ring_writes`.
- Group receipts by `(phase, shot, ordinal, kind)` and match all eight PIDs/ranks and batch identities. Ordinals 0 and 1 are the full-batch SWA builds, and ordinal 2 is the ring comparison. `prev_row_indices` is compared against stock within each rank. The other tensors must also agree across ranks. The reducer requires at least one complete shot per phase and rejects failed or incomplete logged shots. Use `summarize(Path(run_dir), service['workers'])` or `python3 -B shadow/summarize.py "$run_dir" "$run_dir/service-identity.json"`. RSI witness prefix is `vllm.v1.worker.gpu.pcp_manager:_tra81_shadow_compare`. [Reducer](summarize.py)
- The overlay targets all eight Worker participants. EngineCore abstains. The `PCPManager` base is the committed TRA-80 source with RSI hash `a84baccf7ca076a0` and transaction `txn-a6cf8a0d`. The wheel file hash `286b4edacc8deccd` is stale while that layer is active. Before and after undo, compare all four module fingerprints on the same workers and verify TRA-80 is still committed. [Retained source binding](../../../rps-nmz30-TRA-80-formal-20261206_142038-VCqSm7Yp/retained-source-binding.json) · [Generated manifest](generated/candidate.json)

## Source binding and performance

| Runtime module | Source reference | Base RSI hash |
| --- | --- | --- |
| `vllm.v1.worker.gpu.pcp_manager` | Core retained `ac16089b56c7b870d45c377adedb673c2342ae77` | `a84baccf7ca076a0` |
| `vllm.models.deepseek_v41.sparse_mla` | Core `c440c089fe9621c5b03e1618cf86a13e95de8bf1`, identical blob at `ac16089` | `6e74963e73ca0918` |
| `vllm.models.deepseek_v41.compressor` | Same Core commits, identical blob at both | `9ff13496756830cf` |
| `hcu_adapter.kernels.pcp_dspark` | Adapter `6a1648f1389a5aeb3ca8bf8886215ccccdb494ba` | `1e91ec5871c8b13e` |

The retained archive identifies Core wheel `0.33.0+dtk2610.torch2130.2611101131.g7364da` and Plugin `947c66a38e6e539961da3640e49b04ba48da2dae`. The `20261206_134918_9FHgbQ` Python stack names the SWA and Adapter ring functions at lines 78 and 63. Retained `PCPManager` byte identity is verified against the accepted payload and local `ac16089` Git object. The other hashes are from local Git source and remain subject to the RSI participant’s runtime base checks. [Source manifest](../candidate.json) · [nmz30 trace](../nmz30-trace-audit.json)

For the three calls the formal candidate removes, the five nmz30 steps show **0.110–0.124 ms total** from the last rank’s kernel start to the last completion, summed per call. Including the two preserved compact calls brings this to **0.178–0.197 ms per step**. The 10.446 ms ring and 5.000 ms SWA samples came from rank 0 of the earlier trace while it waited for peers. This blocks the queue’s ≥10 ms claim on the available evidence. The archive cannot measure how removing synchronization would change execution overlap. A successful shadow establishes sampled tensor equality only. [Eight-rank timing summary](../trace-summary.json)
