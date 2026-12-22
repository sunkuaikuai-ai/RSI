## TRA-117 nmz10 PCP8 verification

The initial lazy RCCL group failed a 32 MiB allocation. Preinitializing its gather before KV sizing recovered the same fixed node and container. Three formal pairs on the recovered service passed. 64K gains were small and within run-to-run spread. The slow third 4K A arm inflated aggregate 4K gains. The first two pairs also met the 4K bound. The repaired 64K witness recorded 640 enqueues and 640 waits on every rank. HumanEval met the inclusive 156/164 gate.

| Workload | A RPS | B RPS | RPS change | A P95 TTFT | B P95 TTFT | TTFT gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4K | 11.4220 | 12.7663 | +11.77% | 2058.8 ms | 1437.7 ms | +30.17% |
| 64K | 6.8125 | 6.8237 | +0.16% | 2789.7 ms | 2781.0 ms | +0.31% |

Each formal batch completed 64/64 requests with zero failures.

64K witness hits by rank

- Rank 0 recorded _rsi_async_kv_enqueued=640, _rsi_async_kv_waited=640
- Rank 1 recorded _rsi_async_kv_enqueued=640, _rsi_async_kv_waited=640
- Rank 2 recorded _rsi_async_kv_enqueued=640, _rsi_async_kv_waited=640
- Rank 3 recorded _rsi_async_kv_enqueued=640, _rsi_async_kv_waited=640
- Rank 4 recorded _rsi_async_kv_enqueued=640, _rsi_async_kv_waited=640
- Rank 5 recorded _rsi_async_kv_enqueued=640, _rsi_async_kv_waited=640
- Rank 6 recorded _rsi_async_kv_enqueued=640, _rsi_async_kv_waited=640
- Rank 7 recorded _rsi_async_kv_enqueued=640, _rsi_async_kv_waited=640

HumanEval scored 156/164 against nmz10:1659.

Local commits `f13dc7982d9b05dc5a2f823a6b3001af707093fc`, `2279a87298bba1de5add91913c2f6766a4566d59`.

Evidence `regression-nmz10-tra115-118-20261208_180608-YyTY8SGl/TRA-117-retry-performance.json`.
